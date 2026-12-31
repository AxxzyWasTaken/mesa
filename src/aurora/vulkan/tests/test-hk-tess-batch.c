/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Batched tessellation stages (hk_tess_batch.c): the real
 * hk_launch_tess_batched(), side streams, splice, flush points and
 * hk_cs_merge_cdm(), with launches, cache flushes, chunks and stream links
 * replaced by words this test decodes again. No GPU or DRM calls.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_tess_batch.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned tests, failures;

#define T(name, cond)                                                          \
   do {                                                                        \
      tests++;                                                                 \
      if (!(cond)) {                                                           \
         failures++;                                                           \
         printf("FAIL %s line %d\n", name, __LINE__);                          \
      } else                                                                   \
         printf("PASS %s\n", name);                                            \
   } while (0)

/* Records, one word each; a link carries its target in the next two. */
enum {
   LAUNCH = 0x10000000, /* | draw << 4 | stage */
   WEAK = 0x20000000,   /* the weak ordering tail of a launch */
   STRONG = 0x30000000, /* a cache flush */
   LINK = 0x40000000,
   OTHER = 0x50000000,  /* unrelated pre-graphics work */
   KIND = 0xf0000000,
};

#define CHUNK 65536
static void *chunks[1024];
static unsigned nchunks;

static struct agx_ptr
chunk_alloc(void)
{
   assert(nchunks < ARRAY_SIZE(chunks));
   void *p = calloc(1, CHUNK);
   chunks[nchunks++] = p;
   return (struct agx_ptr){.cpu = p, .gpu = (uintptr_t)p};
}

struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   (void)cmd;
   (void)alignment;
   assert(size <= CHUNK);
   return chunk_alloc();
}

void *
hk_cmd_buffer_emit_cs_jump(struct hk_cmd_buffer *cmd, void *current,
                           uint64_t target, bool vdm)
{
   (void)cmd;
   assert(!vdm);
   uint32_t *w = current;
   w[0] = LINK;
   memcpy(&w[1], &target, sizeof(target));
   return (uint8_t *)current + AGX_CDM_STREAM_LINK_LENGTH;
}

void
hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd)
{
   assert(!cmd->state.fs2cs.pending);
}

/* The streams here record no sparse sites (hk_cs::sparse_sites stays zero),
 * so the merge never moves any. */
void
hk_cmd_buffer_move_sparse_sites(struct hk_cmd_buffer *cmd, const void *from,
                                const void *from_end, uint8_t *to, size_t skip)
{
   assert(!"no sparse sites are recorded");
}

/* As the driver's: move to a new chunk through a link when the space does
 * not fit. */
void
hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       size_t space)
{
   if (hk_cs_space_fits((uint8_t *)cs->end - (uint8_t *)cs->current, space,
                        AGX_CDM_STREAM_LINK_LENGTH))
      return;

   struct agx_ptr t = chunk_alloc();
   hk_cmd_buffer_emit_cs_jump(cmd, cs->current, t.gpu, false);
   cs->current = t.cpu;
   cs->end = (uint8_t *)t.cpu + CHUNK;
   cs->chunk = t;
   cs->stream_linked = true;
}

static void
put(struct hk_cs *cs, uint32_t word)
{
   *(uint32_t *)cs->current = word;
   cs->current = (uint8_t *)cs->current + 4;
}

static bool stub_alias_scope;
static unsigned alias_site_notes;

bool
hk_cmd_alias_scope(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   return stub_alias_scope;
}

void
hk_cdm_note_alias_site(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   alias_site_notes++;
}

/* As hk_cdm_flush(): strengthen a trailing barrier in place, else append. */
void
hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs)
{
   if (dev && agx_chip_is_agx2(dev->dev.chip)) {
      cs->cdm_flush_pending = false;
      if (cs->current == cs->strong_flush_end)
         return;
      put(cs, STRONG);
      cs->strong_flush_end = cs->current;
      cs->weak_barrier_end = NULL;
      cs->stats.flushes++;
      return;
   }
   if (cs->current == cs->strong_flush_end)
      return;
   if (cs->current == cs->weak_barrier_end)
      ((uint32_t *)cs->current)[-1] = STRONG;
   else
      put(cs, STRONG);
   cs->strong_flush_end = cs->current;
   cs->weak_barrier_end = NULL;
   cs->stats.flushes++;
}

void
hk_agx3_prepare_cdm_launch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                           bool needs_flush, bool writes_images,
                           bool one_address)
{
   (void)needs_flush;
   (void)writes_images;
   (void)one_address;
   if (cs->pending_robust_index_flush || cs->pending_indirect_vdm_flush ||
       cs->pending_dgc_prep_flush ||
       cs->pending_pre_gfx_overlap_class != HK_PRE_GFX_OVERLAP_NONE) {
      hk_cdm_cache_flush(hk_cmd_buffer_device(cmd), cs);
      cs->pending_robust_index_flush = false;
      cs->pending_indirect_vdm_flush = false;
      cs->pending_dgc_prep_flush = false;
      cs->pending_pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;
   }
}

/* A native launch: the record and its weak ordering tail. */
static void
launch(struct hk_cs *cs, unsigned draw, unsigned stage)
{
   hk_ensure_cs_has_space(cs->cmd, cs, 0x2000);
   put(cs, LAUNCH | draw << 4 | stage);
   put(cs, WEAK);
   cs->weak_barrier_end = cs->current;
   cs->stats.cmds++;
}

static unsigned cur_draw;

static unsigned
stage_of(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   for (unsigned i = 0; i < HK_TESS_STAGES; ++i) {
      if (cmd->tess_batch.stages[i] == cs)
         return i;
   }
   for (unsigned i = 0; i < HK_GS_STAGES; ++i) {
      if (cmd->gs_batch.stages[i] == cs)
         return i;
   }
   for (unsigned i = 0; i < HK_MESH_CONS_STAGES; ++i) {
      if (cmd->mesh_cons_batch.stages[i] == cs)
         return i;
   }
   abort();
}

static unsigned m5_dispatches;
static unsigned g18_dispatches;
static unsigned agx2_dispatches;
static unsigned dgc_patch_flushes;

static void
launch_agx2(struct hk_device *dev, struct hk_cs *cs, unsigned draw,
            unsigned stage, bool allow_defer)
{
   const bool pre_gfx_overlap =
      cs == cs->cmd->current_cs.pre_gfx &&
      hk_cmd_pre_gfx_overlap_class(cs->cmd) != HK_PRE_GFX_OVERLAP_NONE;
   const bool defer = allow_defer && pre_gfx_overlap &&
                      !HK_PERF(dev, FULLCDMBARRIER) &&
                      agx_chip_is_agx2(dev->dev.chip);
   if (!defer && cs->cdm_flush_pending)
      hk_cdm_cache_flush(dev, cs);
   hk_ensure_cs_has_space(cs->cmd, cs, 0x2000);
   put(cs, LAUNCH | draw << 4 | stage);
   cs->stats.cmds++;
   if (defer)
      cs->cdm_flush_pending = true;
   else
      hk_cdm_cache_flush(dev, cs);
}

uint64_t
hk_upload_usc_words(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                    struct hk_linked_shader *linked)
{
   (void)cmd;
   (void)s;
   (void)linked;
   return 0x100u;
}

void
hk_dispatch_with_usc_launch(struct hk_device *dev, struct hk_cs *cs,
                            struct agx_cdm_launch_word_0_packed launch_w0,
                            uint32_t usc, struct agx_grid grid,
                            struct agx_workgroup local_size, bool allow_defer)
{
   (void)launch_w0;
   (void)usc;
   (void)local_size;
   if (agx_is_indirect(grid) || grid.count[0]) {
      agx2_dispatches++;
      launch_agx2(dev, cs, cur_draw, stage_of(cs->cmd, cs), allow_defer);
   }
}

static void
launch_g18(struct hk_cs *cs, unsigned draw, unsigned stage)
{
   assert(!cs->stream_linked && !cs->g18_dispatch_sealed);
   assert(cs->stats.cmds + 1 < HK_AGX3D_BATCH_LAUNCHES);
   put(cs, LAUNCH | draw << 4 | stage);
   put(cs, STRONG);
   cs->strong_flush_end = cs->current;
   cs->memory_flush_end = stub_alias_scope ? cs->current : NULL;
   cs->weak_barrier_end = NULL;
   cs->app_dispatch_end = cs->current;
   cs->g18_compute_resources.version = 2;
   cs->g18_compute_resources.flags = 1u;
   cs->g18_compute_resources.registers_16 =
      MAX2(cs->g18_compute_resources.registers_16, 16u + stage);
   cs->stats.cmds++;
}

/* The VS and TCS/GS launches. */
void
hk_dispatch_g17p_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s, struct agx_grid grid,
                        struct agx_workgroup local_size)
{
   (void)s;
   (void)local_size;
   if (agx_is_indirect(grid) || grid.count[0])
      launch(cs, cur_draw, stage_of(cmd, cs));
}

void
hk_dispatch_m5_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                      struct hk_shader *s, struct agx_grid grid,
                      struct agx_workgroup local_size)
{
   (void)s;
   (void)local_size;
   if (agx_is_indirect(grid) || grid.count[0]) {
      m5_dispatches++;
      launch(cs, cur_draw, stage_of(cmd, cs));
   }
}

void
hk_dispatch_g17g_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s, struct agx_grid grid,
                        struct agx_workgroup local_size)
{
   (void)s;
   (void)local_size;
   assert(!agx_is_indirect(grid));
   if (grid.count[0]) {
      g18_dispatches++;
      launch_g18(cs, cur_draw, stage_of(cmd, cs));
   }
}

static uint32_t last_precomp_threads;
static enum libagx_program last_precomp_idx;
static unsigned precomp_log_count;
static enum libagx_program precomp_log_idx[16];
static uint32_t precomp_log_threads[16];
static uint64_t last_tess_setup_batch_jobs;
static uint32_t last_tess_setup_batch_count;
static uint64_t last_tess_prefix_batch_params;
static uint32_t last_tess_prefix_batch_count;

/* The precompiled kernels, through the pre-graphics getter as the driver's
 * hk_dispatch_precomp_g17p(); a batched launch asks for no flush (or
 * AGX_BARRIER_OVERLAP | AGX_PREGFX on AGX2). */
void
hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                    enum agx_barrier barrier, enum libagx_program idx,
                    void *data, size_t data_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   assert(barrier == AGX_PREGFX ||
          (agx2 && barrier == (AGX_BARRIER_OVERLAP | AGX_PREGFX)));
   if (!agx_is_indirect(grid) && !grid.count[0])
      return;
   if (idx == LIBAGX_TESS_SETUP_INDIRECT_BATCH &&
       data_size >= sizeof(uint64_t) + sizeof(uint32_t)) {
      memcpy(&last_tess_setup_batch_jobs, data, sizeof(uint64_t));
      memcpy(&last_tess_setup_batch_count, (const uint8_t *)data + 8,
             sizeof(uint32_t));
   } else if (idx == LIBAGX_PREFIX_SUM_TESS_BATCH &&
              data_size >= sizeof(uint64_t) + sizeof(uint32_t)) {
      memcpy(&last_tess_prefix_batch_params, data, sizeof(uint64_t));
      memcpy(&last_tess_prefix_batch_count, (const uint8_t *)data + 8,
             sizeof(uint32_t));
   }
   last_precomp_idx = idx;
   last_precomp_threads = agx_is_indirect(grid) ? 0 : grid.count[0];
   if (precomp_log_count < ARRAY_SIZE(precomp_log_idx)) {
      precomp_log_idx[precomp_log_count] = idx;
      precomp_log_threads[precomp_log_count] = last_precomp_threads;
      precomp_log_count++;
   }
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
   if (agx2) {
      const bool allow_defer = (barrier & AGX_BARRIER_OVERLAP) != 0;
      launch_agx2(dev, cs, cur_draw, stage_of(cmd, cs), allow_defer);
   } else if (agx_chip_is_agx3d(dev->dev.chip)) {
      launch_g18(cs, cur_draw, stage_of(cmd, cs));
   } else {
      /* On G15 (agx_chip_indirect_geometry_flush), hk_dispatch_precomp_g17p()
       * upgrades any trailing barrier before an indirect-local launch; verify
       * hk_tess_batch.c never left a bare launch with no trailing barrier. */
      if (agx_is_indirect(grid) && agx_chip_indirect_geometry_flush(dev->dev.chip) &&
          cs->stats.cmds) {
         assert(cs->current == cs->weak_barrier_end ||
                cs->current == cs->strong_flush_end);
         hk_cdm_cache_flush(dev, cs);
      }
      launch(cs, cur_draw, stage_of(cmd, cs));
   }
}

static uint8_t test_pool_buf[262144];
static uint32_t test_pool_off;
struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd,
                        struct hk_uploader *uploader, uint32_t size,
                        uint32_t alignment, enum hk_cmd_bo_type type)
{
   (void)cmd;
   (void)uploader;
   (void)type;
   assert(size <= 65536);
   uint32_t align = alignment ? alignment : 8u;
   uint32_t off = (test_pool_off + align - 1u) & ~(align - 1u);
   if (off + size > sizeof(test_pool_buf))
      off = 0;
   test_pool_off = off + size;
   return (struct agx_ptr){
      .cpu = test_pool_buf + off,
      .gpu = (uint64_t)(uintptr_t)(test_pool_buf + off),
   };
}

/* hk_launch_tess_batched() for one direct draw. `skip` stages dispatch nothing
 * (an empty grid); the count and tessellate stages share one grid, and the
 * prefix sum is batched across the draws at flush time. */
#define SKIP_TESS                                                              \
   (BITFIELD_BIT(HK_TESS_STAGE_COUNT) | BITFIELD_BIT(HK_TESS_STAGE_TESSELLATE))
static void
record_draw(struct hk_cmd_buffer *cmd, unsigned draw, unsigned skip)
{
   static struct hk_shader vs, tcs;
   vs.b.info.stats.instrs = tcs.b.info.stats.instrs = 2;
   tcs.info.tess.tcs_output_patch_size = 3;

   const struct agx_grid none = agx_1d(0);
   cur_draw = draw;
   hk_launch_tess_batched(
      cmd, NULL, &vs, &tcs,
      skip & BITFIELD_BIT(HK_TESS_STAGE_VS) ? none : agx_1d(3),
      skip & BITFIELD_BIT(HK_TESS_STAGE_TCS) ? none : agx_1d(3),
      skip & SKIP_TESS ? none : agx_1d(1),
      (struct hk_tess_info){.mode = TESS_PRIMITIVE_TRIANGLES},
      0x80000000ull + (uint64_t)draw * 128ull);
}

static void
record_indirect_draw(struct hk_cmd_buffer *cmd, unsigned draw)
{
   static struct hk_shader vs, tcs;
   vs.b.info.stats.instrs = tcs.b.info.stats.instrs = 2;
   tcs.info.tess.tcs_output_patch_size = 3;

   const struct libagx_tess_setup_indirect_args tsi = {
      .p = 0x90000000ull + (uint64_t)draw * 128ull,
      .grids = 0xa0000000ull + (uint64_t)draw * 72ull,
      .vp = 0xb0000000ull + (uint64_t)draw * 64ull,
      .indirect = 0xc0000000ull + (uint64_t)draw * 20ull,
      .in_index_buffer = 0xd0000000ull,
      .in_index_buffer_range_el = 1024u + draw,
      .in_index_size_B = 4u,
      .vertex_outputs = 0x3ull,
      .tcs_statistic = 0,
   };
   cur_draw = draw;
   hk_launch_tess_batched(
      cmd, &tsi, &vs, &tcs, agx_grid_indirect_local(tsi.grids),
      agx_grid_indirect_local(tsi.grids + 24u),
      agx_grid_indirect_local(tsi.grids + 48u),
      (struct hk_tess_info){.mode = TESS_PRIMITIVE_TRIANGLES}, tsi.p);
}

/* Other work for the pre-graphics stream, ending in a flush. */
static void
other_work(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   put(cs, OTHER);
   cs->stats.cmds++;
   hk_cdm_cache_flush(NULL, cs);
}

/* The records of a stream in execution order, following its links. A link
 * must follow a barrier, or start the stream; returns the record count. */
static unsigned
decode(const struct hk_cs *cs, uint32_t *out, unsigned max, bool *link_ok)
{
   const uint32_t *w = cs->start;
   unsigned n = 0;
   *link_ok = true;
   while ((const void *)w != cs->current) {
      if ((*w & KIND) == LINK) {
         uint64_t target;
         memcpy(&target, &w[1], sizeof(target));
         if (n && (out[n - 1] & KIND) != WEAK && (out[n - 1] & KIND) != STRONG)
            *link_ok = false;
         w = (const uint32_t *)(uintptr_t)target;
         continue;
      }
      assert(n < max);
      out[n++] = *w++;
   }
   return n;
}

static unsigned
count(const uint32_t *r, unsigned n, uint32_t kind)
{
   unsigned c = 0;
   for (unsigned i = 0; i < n; ++i)
      c += (r[i] & KIND) == kind;
   return c;
}

/* Direct tessellation batches emit draws launches per non-batched stage
 * (VS, TCS, COUNT, TESSELLATE) and ceil(draws / 4096) batched launches in
 * HK_TESS_STAGE_PREFIX_SUM, with empty SETUP skipped. */
static unsigned
tess_prefix_sum_launches(unsigned draws)
{
   return (draws + 4095u) / 4096u;
}

static unsigned
tess_direct_expected_cmds(unsigned draws, unsigned skip)
{
   unsigned cmds = 0;
   for (unsigned stage = HK_TESS_STAGE_VS; stage < HK_TESS_STAGES; ++stage) {
      if (skip & BITFIELD_BIT(stage))
         continue;
      cmds += stage == HK_TESS_STAGE_PREFIX_SUM
                 ? tess_prefix_sum_launches(draws)
                 : draws;
   }
   return cmds;
}

/* Whether r is `draws` launches of each stage not in `skip`, stage by stage
 * in draw order (with batched PREFIX_SUM launches and optional SETUP), with
 * weak ordering barriers between internal stages when `weak_inter_stage` is
 * true and a strong cache flush after SETUP and the final stage (or every
 * stage when `weak_inter_stage` is false). */
static bool
stage_major_ex(const uint32_t *r, unsigned n, unsigned first, unsigned draws,
               unsigned skip, bool weak_inter_stage)
{
   /* Direct tessellation tests skip HK_TESS_STAGE_SETUP by default. */
   skip |= BITFIELD_BIT(HK_TESS_STAGE_SETUP);

   int last_stage = -1;
   for (unsigned stage = 0; stage < HK_TESS_STAGES; ++stage) {
      if (!(skip & BITFIELD_BIT(stage)))
         last_stage = (int)stage;
   }
   unsigned i = 0;
   for (unsigned stage = 0; stage < HK_TESS_STAGES; ++stage) {
      if (skip & BITFIELD_BIT(stage))
         continue;
      if (stage == HK_TESS_STAGE_PREFIX_SUM) {
         const unsigned chunks = tess_prefix_sum_launches(draws);
         for (unsigned c = 0; c < chunks; ++c) {
            if (i >= n || (r[i] & (KIND | 0xf)) != (LAUNCH | stage))
               return false;
            i++;
         }
      } else {
         for (unsigned d = first; d < first + draws; ++d) {
            if (i >= n || r[i++] != (LAUNCH | d << 4 | stage))
               return false;
         }
      }
      const uint32_t want =
         (weak_inter_stage && (int)stage < last_stage) ? WEAK : STRONG;
      if (i >= n || r[i++] != want)
         return false;
   }
   return i == n;
}

static bool
stage_major(const uint32_t *r, unsigned n, unsigned first, unsigned draws,
            unsigned skip)
{
   return stage_major_ex(r, n, first, draws, skip, true);
}

static unsigned
tess_setup_launches(unsigned draws)
{
   return (draws + 1023u) / 1024u;
}

static bool
stage_major_indirect(const uint32_t *r, unsigned n, unsigned first,
                     unsigned draws, bool weak_inter_stage)
{
   unsigned i = 0;
   for (unsigned stage = 0; stage < HK_TESS_STAGES; ++stage) {
      if (stage == HK_TESS_STAGE_SETUP) {
         const unsigned chunks = tess_setup_launches(draws);
         for (unsigned c = 0; c < chunks; ++c) {
            if (i >= n || (r[i] & (KIND | 0xf)) != (LAUNCH | stage))
               return false;
            i++;
         }
      } else if (stage == HK_TESS_STAGE_PREFIX_SUM) {
         const unsigned chunks = tess_prefix_sum_launches(draws);
         for (unsigned c = 0; c < chunks; ++c) {
            if (i >= n || (r[i] & (KIND | 0xf)) != (LAUNCH | stage))
               return false;
            i++;
         }
      } else {
         for (unsigned d = first; d < first + draws; ++d) {
            if (i >= n || r[i++] != (LAUNCH | d << 4 | stage))
               return false;
         }
      }
      const bool force_strong =
         stage == HK_TESS_STAGE_SETUP || stage == HK_TESS_STAGE_TESSELLATE;
      const uint32_t want =
         (weak_inter_stage && !force_strong) ? WEAK : STRONG;
      if (i >= n || r[i++] != want)
         return false;
   }
   return i == n;
}

static struct hk_cmd_buffer *
new_cmd(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   dev->dev.chip = AGX_CHIP_G17P;
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   cmd->vk.base.device = &dev->vk;
   list_inithead(&cmd->control_streams);
   return cmd;
}

static struct hk_cs *
open_pre_gfx(struct hk_cmd_buffer *cmd)
{
   return hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
}

#define MAX_RECORDS (16384 * HK_TESS_STAGES + 64)
static uint32_t r[MAX_RECORDS];

int
main(void)
{
   bool link_ok;
   unsigned n;

   /* Three draws: five flushes, not fifteen, and no weak barrier between
    * the launches of a stage. */
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *pre = open_pre_gfx(cmd);
   for (unsigned d = 0; d < 3; ++d)
      record_draw(cmd, d, 0);
   T("pending until a flush point",
     pre->current == pre->start && cmd->tess_batch.draws == 3);
   void *roots[HK_TESS_STAGES];
   for (unsigned i = 0; i < HK_TESS_STAGES; ++i)
      roots[i] = cmd->tess_batch.stages[i]->start;
   alias_site_notes = 0;
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("3 draws: stage-major", stage_major(r, n, 0, 3, 0));
   T("3 draws: 4 weak + 1 final strong barrier",
     count(r, n, STRONG) == 1 && count(r, n, WEAK) == 4 &&
     alias_site_notes == 4);
   T("3 draws: stats",
     pre->stats.cmds == tess_direct_expected_cmds(3, 0) &&
        cmd->tess_batch.draws == 0);
   bool kept = true;
   for (unsigned i = 0; i < HK_TESS_STAGES; ++i) {
      const struct hk_cs *stage = cmd->tess_batch.stages[i];
      kept &= stage && stage->start == roots[i] && stage->current == roots[i] &&
              !stage->stats.cmds;
   }
   T("copied side streams keep their roots, empty", kept);

   /* Alternating with other pre-graphics work reuses the five roots: no new
    * chunks beyond what the pre-graphics stream itself fills. */
   const unsigned chunks_before = nchunks;
   for (unsigned d = 3; d < 2003; ++d) {
      record_draw(cmd, d, 0);
      other_work(cmd);
   }
   T("alternating: roots reused", nchunks - chunks_before <= 2 &&
                                     cmd->tess_batch.stages[0]->start == roots[0]);

   /* The same where each stream lies behind a flush: a root that is taken
    * again starts at its chunk and not behind the last flush. */
   cmd = new_cmd();
   hk_cmd_buffer_device(cmd)->cdm_host_write_flush = OTHER;
   open_pre_gfx(cmd);
   bool behind = true;
   for (unsigned d = 0; d < 3; ++d) {
      record_draw(cmd, d, 0);
      other_work(cmd);
      for (unsigned i = 0; i < HK_TESS_STAGES; ++i) {
         const struct hk_cs *stage = cmd->tess_batch.stages[i];
         behind &= stage->host_write_flush && !stage->stats.cmds &&
                   stage->start == (uint8_t *)stage->chunk.cpu +
                                      HK_HOST_WRITE_FLUSH_SIZE &&
                   stage->addr == stage->chunk.gpu + HK_HOST_WRITE_FLUSH_SIZE;
         if (!d)
            roots[i] = stage->start;
         behind &= stage->start == roots[i];
      }
   }
   T("roots behind a flush stay where they are", behind);

   /* 1024 draws: each stage fits its 16 KiB side root unlinked, while all
    * five together outgrow the 16 KiB pre-graphics root so it links to a new
    * chunk and still copies the side streams. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   for (unsigned d = 0; d < 1024; ++d)
      record_draw(cmd, d, 0);
   for (unsigned i = 0; i < HK_TESS_STAGES; ++i)
      roots[i] = cmd->tess_batch.stages[i]->start;
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("1024 draws: stage-major", stage_major(r, n, 0, 1024, 0));
   T("1024 draws: 4 weak + 1 strong barrier",
     count(r, n, STRONG) == 1 && count(r, n, WEAK) == 4);
   T("1024 draws: linked", pre->stream_linked);
   T("1024 draws: links follow barriers", link_ok);
   T("1024 draws: copied into the linked stream",
     cmd->tess_batch.stages[HK_TESS_STAGE_VS] &&
        cmd->tess_batch.stages[HK_TESS_STAGE_TESSELLATE] &&
        cmd->tess_batch.stages[HK_TESS_STAGE_VS]->start ==
           roots[HK_TESS_STAGE_VS] &&
        cmd->tess_batch.stages[HK_TESS_STAGE_TESSELLATE]->start ==
           roots[HK_TESS_STAGE_TESSELLATE]);

   /* 16384 draws: side streams of more than one chunk are linked to instead
    * of copied, and become part of the pre-graphics stream. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   for (unsigned d = 0; d < 16384; ++d)
      record_draw(cmd, d, 0);
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("16384 draws: links follow barriers", link_ok);
   /* A side stream's own chunk links keep an intra-stage weak barrier before
    * them (between two launches of the same stage). */
   unsigned weak = 0, m = 0;
   for (unsigned i = 0; i < n; ++i) {
      const bool intra_stage_weak =
         (r[i] & KIND) == WEAK && i > 0 && i + 1 < n &&
         (r[i - 1] & KIND) == LAUNCH && (r[i + 1] & KIND) == LAUNCH &&
         (r[i - 1] & 0xf) == (r[i + 1] & 0xf);
      if (intra_stage_weak)
         weak++;
      else
         r[m++] = r[i];
   }
   T("16384 draws: stage-major, weak barriers only at chunk links & stage boundaries",
     stage_major(r, m, 0, 16384, 0) && weak && weak < 5 * 4);
   T("16384 draws: 1 final flush + 4 inter-stage weak",
     count(r, m, STRONG) == 1 && count(r, m, WEAK) == 4);
   T("16384 draws: linked side streams handed over",
     !cmd->tess_batch.stages[HK_TESS_STAGE_VS] &&
        !cmd->tess_batch.stages[HK_TESS_STAGE_TESSELLATE] &&
        cmd->tess_batch.stages[HK_TESS_STAGE_PREFIX_SUM] != NULL);

   /* A small batch after that is still copied, into the linked stream. */
   const unsigned linked_before = n;
   for (unsigned d = 0; d < 3; ++d)
      record_draw(cmd, d, 0);
   for (unsigned i = 0; i < HK_TESS_STAGES; ++i)
      roots[i] = cmd->tess_batch.stages[i]->start;
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("into a linked stream: copied",
     stage_major(r + linked_before, n - linked_before, 0, 3, 0) && link_ok &&
        cmd->tess_batch.stages[HK_TESS_STAGE_VS]->start ==
           roots[HK_TESS_STAGE_VS] &&
        cmd->tess_batch.stages[HK_TESS_STAGE_TESSELLATE]->start ==
           roots[HK_TESS_STAGE_TESSELLATE]);

   /* A stage that exactly fills what is left of the pre-graphics chunk is
    * still copied whole, its flush in place, the link to the next chunk
    * after that flush. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   for (unsigned d = 0; d < 3; ++d)
      record_draw(cmd, d, 0);
   const struct hk_cs *vs0 = cmd->tess_batch.stages[HK_TESS_STAGE_VS];
   pre->end = (uint8_t *)pre->current +
              ((uint8_t *)vs0->current - (uint8_t *)vs0->start) +
              AGX_CDM_STREAM_LINK_LENGTH + HK_CS_SPACE_PADDING;
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("exact fit: barrier before the link",
     stage_major(r, n, 0, 3, 0) && count(r, n, STRONG) == 1 &&
        count(r, n, WEAK) == 4 && link_ok && pre->stream_linked);

   /* A patch site at a stage's tail (hk_cdm_note_alias_site()) stays: the
    * next draw's launch goes after it. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   record_draw(cmd, 0, 0);
   struct hk_cs *pinned = cmd->tess_batch.stages[HK_TESS_STAGE_VS];
   pinned->alias_pin = pinned->current;
   record_draw(cmd, 1, 0);
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("patch site: kept", n > 2 && r[0] == (LAUNCH | HK_TESS_STAGE_VS) &&
                            r[1] == WEAK && count(r, n, WEAK) == 5 &&
                            count(r, n, STRONG) == 1);

   /* Other pre-graphics work splits the batch: it follows the tessellation
    * of the draws before it and precedes that of the draws after it. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   record_draw(cmd, 0, 0);
   record_draw(cmd, 1, 0);
   other_work(cmd);
   T("other work flushes the batch", cmd->tess_batch.draws == 0);
   record_draw(cmd, 2, 0);
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   const unsigned first = tess_direct_expected_cmds(2, 0) + 5;
   T("split: first batch", stage_major(r, first, 0, 2, 0));
   T("split: other work after it", n > first && r[first] == OTHER &&
                                      r[first + 1] == STRONG);
   T("split: second batch",
     stage_major(r + first + 2, n - first - 2, 2, 1, 0));

   /* The batch's own fetch of the pre-graphics stream does not flush it. */
   record_draw(cmd, 3, 0);
   cmd->tess_batch.recording = true;
   T("recording: kept", open_pre_gfx(cmd) == pre && cmd->tess_batch.draws == 1);
   cmd->tess_batch.recording = false;

   /* The end of the render splices what is pending. */
   const unsigned before = n;
   hk_cmd_buffer_end_graphics(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("end of render flushes", cmd->current_cs.pre_gfx == NULL &&
                                 cmd->tess_batch.draws == 0 &&
                                 stage_major(r + before, n - before, 3, 1, 0));

   /* Stages without launches add no barrier: no two barriers adjacent. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   const unsigned skip = BITFIELD_BIT(HK_TESS_STAGE_TCS);
   for (unsigned d = 0; d < 4; ++d)
      record_draw(cmd, d, skip);
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("empty stage: no barrier for it",
     stage_major(r, n, 0, 4, skip) && count(r, n, STRONG) == 1 &&
        count(r, n, WEAK) == 3);

   /* A launch that a stage then skips (an empty grid after its tail was
    * dropped) still gets a barrier after it. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   record_draw(cmd, 0, 0);
   record_draw(cmd, 1, ~BITFIELD_BIT(HK_TESS_STAGE_PREFIX_SUM));
   cur_draw = 0;
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   const uint32_t skipped[] = {
      LAUNCH | HK_TESS_STAGE_VS, WEAK, LAUNCH | HK_TESS_STAGE_TCS, WEAK,
      LAUNCH | HK_TESS_STAGE_COUNT, WEAK, LAUNCH | HK_TESS_STAGE_PREFIX_SUM,
      WEAK, LAUNCH | HK_TESS_STAGE_TESSELLATE, STRONG,
   };
   T("skipped last launch: flushed",
     n == ARRAY_SIZE(skipped) && !memcmp(r, skipped, sizeof(skipped)) &&
        last_precomp_idx == LIBAGX_PREFIX_SUM_TESS_BATCH &&
        last_precomp_threads == 2048);

   /* ... and a chunk link the next draw needs comes after that barrier, which
    * is put back, not right after the launch. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   record_draw(cmd, 0, 0);
   record_draw(cmd, 1, BITFIELD_BIT(HK_TESS_STAGE_VS));
   struct hk_cs *vs = cmd->tess_batch.stages[HK_TESS_STAGE_VS];
   vs->end = (uint8_t *)vs->current + 0x100;
   record_draw(cmd, 2, 0);
   T("skipped launch, then a link: chunk linked", vs->stream_linked);
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("skipped launch, then a link: link after a barrier",
     link_ok && n > 3 && r[0] == (LAUNCH | HK_TESS_STAGE_VS) && r[1] == WEAK &&
        r[2] == (LAUNCH | 2 << 4 | HK_TESS_STAGE_VS) && r[3] == WEAK);

   /* Nothing pending: no records. */
   hk_tess_batch_flush(cmd);
   T("empty flush", decode(pre, r, MAX_RECORDS, &link_ok) == n);

   /* Reset drops unspliced side streams and queued job arrays. */
   record_draw(cmd, 2, 0);
   hk_tess_batch_reset(cmd);
   T("reset", cmd->tess_batch.draws == 0 &&
                 !cmd->tess_batch.stages[HK_TESS_STAGE_VS] &&
                 !cmd->tess_batch.setup_jobs.size &&
                 !cmd->tess_batch.prefix_sum_params.size);

   /* M5 HAL300 path routes VS/TCS through hk_dispatch_m5_native() and uses
    * weak inter-stage barriers + 1 final strong flush on single-die M5. */
   struct hk_cmd_buffer *m5_cmd = new_cmd();
   hk_cmd_buffer_device(m5_cmd)->dev.chip = AGX_CHIP_G17S;
   struct hk_cs *m5_pre = open_pre_gfx(m5_cmd);
   m5_dispatches = 0;
   for (unsigned d = 0; d < 3; ++d)
      record_draw(m5_cmd, d, 0);
   hk_tess_batch_flush(m5_cmd);
   n = decode(m5_pre, r, MAX_RECORDS, &link_ok);
   T("M5 3 draws: routes VS/TCS via hk_dispatch_m5_native", m5_dispatches == 6);
   T("M5 3 draws: stage-major", stage_major(r, n, 0, 3, 0));
   T("M5 3 draws: 4 weak + 1 strong barrier",
     count(r, n, STRONG) == 1 && count(r, n, WEAK) == 4);
   T("M5 3 draws: stats",
     m5_pre->stats.cmds == tess_direct_expected_cmds(3, 0) &&
        m5_cmd->tess_batch.draws == 0);
   hk_tess_batch_reset(m5_cmd);

   /* Conservative fallbacks keep 5 strong flushes:
    * 1) FULLCDMBARRIER perftest override
    * 2) alias_scope active
    * 3) VS/TCS shader writes storage images
    * 4) dual-die chip without agx_chip_cdm_pure_ssbo_weak() (G17D) */
   {
      struct hk_cmd_buffer *fb_cmd = new_cmd();
      hk_cmd_buffer_device(fb_cmd)->perftest |= HK_PERF_FULLCDMBARRIER;
      struct hk_cs *fb_pre = open_pre_gfx(fb_cmd);
      record_draw(fb_cmd, 0, 0);
      hk_tess_batch_flush(fb_cmd);
      n = decode(fb_pre, r, MAX_RECORDS, &link_ok);
      T("FULLCDMBARRIER keeps 5 strong flushes",
        stage_major_ex(r, n, 0, 1, 0, false) && count(r, n, STRONG) == 5 &&
           count(r, n, WEAK) == 0);
      hk_tess_batch_reset(fb_cmd);
   }
   {
      struct hk_cmd_buffer *fb_cmd = new_cmd();
      struct hk_cs *fb_pre = open_pre_gfx(fb_cmd);
      stub_alias_scope = true;
      record_draw(fb_cmd, 0, 0);
      hk_tess_batch_flush(fb_cmd);
      stub_alias_scope = false;
      n = decode(fb_pre, r, MAX_RECORDS, &link_ok);
      T("alias_scope keeps 5 strong flushes",
        stage_major_ex(r, n, 0, 1, 0, false) && count(r, n, STRONG) == 5 &&
           count(r, n, WEAK) == 0);
      hk_tess_batch_reset(fb_cmd);
   }
   {
      struct hk_cmd_buffer *fb_cmd = new_cmd();
      struct hk_cs *fb_pre = open_pre_gfx(fb_cmd);
      static struct hk_shader vs_img, tcs_plain;
      vs_img.b.info.stats.instrs = tcs_plain.b.info.stats.instrs = 2;
      vs_img.info.writes_images = true;
      tcs_plain.info.tess.tcs_output_patch_size = 3;
      cur_draw = 0;
      hk_launch_tess_batched(fb_cmd, NULL, &vs_img, &tcs_plain, agx_1d(3),
                             agx_1d(3), agx_1d(1),
                             (struct hk_tess_info){.mode = TESS_PRIMITIVE_TRIANGLES},
                             0);
      hk_tess_batch_flush(fb_cmd);
      n = decode(fb_pre, r, MAX_RECORDS, &link_ok);
      T("writes_images VS keeps 5 strong flushes",
        stage_major_ex(r, n, 0, 1, 0, false) && count(r, n, STRONG) == 5 &&
           count(r, n, WEAK) == 0);
      hk_tess_batch_reset(fb_cmd);
   }
   {
      struct hk_cmd_buffer *fb_cmd = new_cmd();
      hk_cmd_buffer_device(fb_cmd)->dev.chip = AGX_CHIP_G17D;
      struct hk_cs *fb_pre = open_pre_gfx(fb_cmd);
      record_draw(fb_cmd, 0, 0);
      hk_tess_batch_flush(fb_cmd);
      n = decode(fb_pre, r, MAX_RECORDS, &link_ok);
      T("dual-die G17D keeps 5 strong flushes",
        stage_major_ex(r, n, 0, 1, 0, false) && count(r, n, STRONG) == 5 &&
           count(r, n, WEAK) == 0);
      hk_tess_batch_reset(fb_cmd);
   }

   /* Which draws may join a batch. */
   struct agx_draw direct = {.b = agx_3d(3, 1, 1)};
   struct agx_draw direct_restart = {.b = agx_3d(3, 1, 1), .restart = true};
   struct agx_draw indirect = {.b = agx_grid_indirect(0x10000)};
   T("batchable: direct (HAL200)",
     hk_tess_batchable(AGX_CHIP_G17P, direct, false, false));
   T("batchable: native AGX3 G15/G16",
     hk_tess_batchable(AGX_CHIP_G15G, direct, false, false) &&
        hk_tess_batchable(AGX_CHIP_G16G, direct, false, false));
   T("batchable: direct (M5 G17S)",
     hk_tess_batchable(AGX_CHIP_G17S, direct, false, false));
   T("batchable: direct (M5 G17G)",
     hk_tess_batchable(AGX_CHIP_G17G, direct, false, false));
   T("batchable: indirect (AGX3B/C)",
     hk_tess_batchable(AGX_CHIP_G17P, indirect, false, false) &&
     hk_tess_batchable(AGX_CHIP_G15G, indirect, false, false) &&
     hk_tess_batchable(AGX_CHIP_G16G, indirect, false, false) &&
     hk_tess_batchable(AGX_CHIP_G17S, indirect, false, false) &&
     hk_tess_batchable(AGX_CHIP_G17G, indirect, false, false));
   T("batchable: not with primitive restart",
     !hk_tess_batchable(AGX_CHIP_G17P, direct_restart, false, false) &&
     !hk_tess_batchable(AGX_CHIP_G15S, direct_restart, false, false) &&
     !hk_tess_batchable(AGX_CHIP_G17S, direct_restart, false, false) &&
     !hk_tess_batchable(AGX_CHIP_G13G, direct_restart, false, false));
   T("batchable: not with a geometry shader",
     !hk_tess_batchable(AGX_CHIP_G17P, direct, true, false) &&
     !hk_tess_batchable(AGX_CHIP_G17S, direct, true, false) &&
     !hk_tess_batchable(AGX_CHIP_G13G, direct, true, false));
   T("batchable: not with queries counting",
     !hk_tess_batchable(AGX_CHIP_G17P, direct, false, true) &&
     !hk_tess_batchable(AGX_CHIP_G17S, direct, false, true) &&
     !hk_tess_batchable(AGX_CHIP_G13G, direct, false, true));
   T("batchable: direct (G18G)",
     hk_tess_batchable(AGX_CHIP_G18G, direct, false, false) &&
        !hk_tess_batchable(AGX_CHIP_G18G, indirect, false, false) &&
        !hk_tess_batchable(AGX_CHIP_G18G, direct_restart, false, false) &&
        !hk_tess_batchable(AGX_CHIP_G18G, direct, true, false) &&
        !hk_tess_batchable(AGX_CHIP_G18G, direct, false, true));
   T("batchable: direct and indirect on AGX2",
     hk_tess_batchable(AGX_CHIP_G13G, direct, false, false) &&
        hk_tess_batchable(AGX_CHIP_G13G, indirect, false, false));

   /* Batched indirect GS draws on G17P: 1 batched setup launch (3 threads) ->
    * 1 strong flush -> 3 low-scratch indirect-local SW VS overlapped ->
    * 1 strong flush -> 3 low-scratch indirect-local SW GS overlapped ->
    * 1 strong flush. */
   {
      struct hk_cmd_buffer *gs_cmd = new_cmd();
      struct hk_cs *gs_pre = open_pre_gfx(gs_cmd);
      static struct hk_shader gs_vs, gs_main;
      gs_vs.b.info.stats.instrs = gs_main.b.info.stats.instrs = 2;
      const struct libagx_gs_setup_indirect_args gsi = {0};
      const struct agx_workgroup wg = agx_workgroup(64, 1, 1);

      for (unsigned d = 0; d < 3; ++d) {
         cur_draw = d;
         hk_launch_gs_batched(gs_cmd, &gsi, &gs_vs, NULL, &gs_main,
                              agx_grid_indirect_local(0x1000 + d * 64),
                              agx_grid_indirect_local(0x2000 + d * 64), wg);
      }
      T("gs batch: pending before flush", gs_cmd->gs_batch.draws == 3 &&
                                             gs_pre->stats.cmds == 0);
      cur_draw = 0;
      other_work(gs_cmd);
      n = decode(gs_pre, r, MAX_RECORDS, &link_ok);
      /* 1 batched setup + STRONG + 3 VS + WEAK + 3 GS + STRONG + OTHER + STRONG = 12. */
      const uint32_t exp_gs[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_SETUP,
         STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_VS,
         WEAK,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_GS,
         STRONG,
         OTHER,
         STRONG,
      };
      T("gs batch: 3 indirect draws batch setup + overlap and flush before other_work",
        link_ok && gs_cmd->gs_batch.draws == 0 && n == ARRAY_SIZE(exp_gs) &&
           memcmp(r, exp_gs, sizeof(exp_gs)) == 0 &&
           last_precomp_idx == LIBAGX_GS_SETUP_INDIRECT_BATCH &&
           last_precomp_threads == 3);
      T("gs batchable predicates",
        hk_gs_batchable(AGX_CHIP_G17P, false, false, false, false) &&
           hk_gs_batchable(AGX_CHIP_G17P, true, false, false, false) &&
           hk_gs_batchable(AGX_CHIP_G17S, false, false, false, false) &&
           hk_gs_batchable(AGX_CHIP_G17S, true, false, false, false) &&
           hk_gs_batchable(AGX_CHIP_G18G, false, false, false, false) &&
           !hk_gs_batchable(AGX_CHIP_G18G, true, false, false, false) &&
           !hk_gs_batchable(AGX_CHIP_G17P, false, true, false, false) &&
           !hk_gs_batchable(AGX_CHIP_G17P, false, false, true, false) &&
           !hk_gs_batchable(AGX_CHIP_G17P, false, false, false, true) &&
           !hk_gs_batchable(AGX_CHIP_G18G, false, true, false, false) &&
           !hk_gs_batchable(AGX_CHIP_G18G, false, false, true, false) &&
           !hk_gs_batchable(AGX_CHIP_G18G, false, false, false, true) &&
           hk_gs_batchable(AGX_CHIP_G13G, false, false, false, false) &&
           hk_gs_batchable(AGX_CHIP_G13G, true, false, false, false) &&
           hk_gs_batchable(AGX_CHIP_G13G, false, true, false, false) &&
           !hk_gs_batchable(AGX_CHIP_G13G, false, true, true, false) &&
           !hk_gs_batchable(AGX_CHIP_G13G, false, false, true, false) &&
           !hk_gs_batchable(AGX_CHIP_G13G, false, false, false, true));

      /* Direct GS draws overlap without separating weak barriers and skip the
       * empty SETUP stage; VS -> GS uses a weak pure-SSBO barrier on G17P. */
      struct hk_cmd_buffer *gs_dir = new_cmd();
      struct hk_cs *dir_pre = open_pre_gfx(gs_dir);
      for (unsigned d = 0; d < 3; ++d) {
         cur_draw = d;
         hk_launch_gs_batched(gs_dir, NULL, &gs_vs, NULL, &gs_main, agx_1d(64),
                              agx_1d(32), wg);
      }
      hk_tess_batch_flush(gs_dir);
      n = decode(dir_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_dir[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_VS,
         WEAK,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_GS,
         STRONG,
      };
      T("gs batch: direct draws overlap without weak barriers",
        link_ok && n == ARRAY_SIZE(exp_dir) &&
           memcmp(r, exp_dir, sizeof(exp_dir)) == 0);
      hk_tess_batch_reset(gs_dir);

      /* High-scratch indirect GS draw -> empty direct GS grid (e.g. 2 vertices
       * on TRIANGLE_LIST) -> non-empty direct GS draw must NOT drop the
       * non-overlapping launch's trailing weak ordering barrier. */
      static struct hk_shader gs_vs_spill, gs_main_spill;
      gs_vs_spill.b.info.stats.instrs = gs_main_spill.b.info.stats.instrs = 2;
      gs_vs_spill.b.info.scratch_size = HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
      gs_main_spill.b.info.scratch_size = HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
      struct hk_cmd_buffer *gs_mix = new_cmd();
      struct hk_cs *mix_pre = open_pre_gfx(gs_mix);
      cur_draw = 0;
      hk_launch_gs_batched(gs_mix, &gsi, &gs_vs_spill, NULL, &gs_main_spill,
                           agx_grid_indirect_local(0x1000),
                           agx_grid_indirect_local(0x2000), wg);
      cur_draw = 1;
      hk_launch_gs_batched(gs_mix, NULL, &gs_vs, NULL, &gs_main, agx_1d(2),
                           agx_1d(0), wg);
      cur_draw = 2;
      hk_launch_gs_batched(gs_mix, NULL, &gs_vs, NULL, &gs_main, agx_1d(3),
                           agx_1d(1), wg);
      cur_draw = 0;
      hk_tess_batch_flush(gs_mix);
      n = decode(mix_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_mix[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_SETUP,
         STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         WEAK,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_VS,
         WEAK,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         WEAK,
         LAUNCH | (2u << 4) | HK_GS_STAGE_GS,
         STRONG,
      };
      T("gs batch: high-scratch indirect -> empty direct -> direct keeps weak barrier",
        link_ok && n == ARRAY_SIZE(exp_mix) &&
           memcmp(r, exp_mix, sizeof(exp_mix)) == 0 &&
           last_precomp_idx == LIBAGX_GS_SETUP_INDIRECT &&
           last_precomp_threads == 1);
      hk_tess_batch_reset(gs_mix);

      /* Direct G17P GS draws must apply the same scratch, SpecTPR scratch,
       * ray-traversal, and FULLCDMBARRIER overlap guards as indirect/G18G. */
      const uint32_t exp_dir_guarded[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         WEAK,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         WEAK,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         WEAK,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
         STRONG,
      };
      {
         struct hk_cmd_buffer *gs_dir_spill = new_cmd();
         struct hk_cs *pre = open_pre_gfx(gs_dir_spill);
         cur_draw = 0;
         hk_launch_gs_batched(gs_dir_spill, NULL, &gs_vs_spill, NULL, &gs_main_spill,
                              agx_1d(64), agx_1d(32), wg);
         cur_draw = 1;
         hk_launch_gs_batched(gs_dir_spill, NULL, &gs_vs, NULL, &gs_main, agx_1d(64),
                              agx_1d(32), wg);
         cur_draw = 0;
         hk_tess_batch_flush(gs_dir_spill);
         n = decode(pre, r, MAX_RECORDS, &link_ok);
         T("gs batch: direct high-scratch draw keeps weak barrier on G17P",
           link_ok && n == ARRAY_SIZE(exp_dir_guarded) &&
              memcmp(r, exp_dir_guarded, sizeof(exp_dir_guarded)) == 0);
         hk_tess_batch_reset(gs_dir_spill);
      }
      {
         static struct hk_shader gs_vs_spec, gs_main_spec;
         gs_vs_spec.b.info.stats.instrs = gs_main_spec.b.info.stats.instrs = 2;
         gs_vs_spec.b.info.agx3_spectpr_scratch_size =
            HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
         gs_main_spec.b.info.agx3_spectpr_scratch_size =
            HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
         struct hk_cmd_buffer *gs_dir_spec = new_cmd();
         struct hk_cs *pre = open_pre_gfx(gs_dir_spec);
         cur_draw = 0;
         hk_launch_gs_batched(gs_dir_spec, NULL, &gs_vs_spec, NULL, &gs_main_spec,
                              agx_1d(64), agx_1d(32), wg);
         cur_draw = 1;
         hk_launch_gs_batched(gs_dir_spec, NULL, &gs_vs, NULL, &gs_main, agx_1d(64),
                              agx_1d(32), wg);
         cur_draw = 0;
         hk_tess_batch_flush(gs_dir_spec);
         n = decode(pre, r, MAX_RECORDS, &link_ok);
         T("gs batch: shader agx3_spectpr_scratch_size keeps weak barrier on G17P",
           link_ok && n == ARRAY_SIZE(exp_dir_guarded) &&
              memcmp(r, exp_dir_guarded, sizeof(exp_dir_guarded)) == 0);
         hk_tess_batch_reset(gs_dir_spec);

         struct hk_cmd_buffer *g18_dir_spec = new_cmd();
         hk_cmd_buffer_device(g18_dir_spec)->dev.chip = AGX_CHIP_G18G;
         struct hk_cs *g18_pre = open_pre_gfx(g18_dir_spec);
         cur_draw = 0;
         hk_launch_gs_batched(g18_dir_spec, NULL, &gs_vs_spec, NULL, &gs_main_spec,
                              agx_1d(64), agx_1d(32), wg);
         cur_draw = 1;
         hk_launch_gs_batched(g18_dir_spec, NULL, &gs_vs, NULL, &gs_main, agx_1d(64),
                              agx_1d(32), wg);
         cur_draw = 0;
         hk_tess_batch_flush(g18_dir_spec);
         n = decode(g18_pre, r, MAX_RECORDS, &link_ok);
         const uint32_t exp_g18_spec[] = {
            LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
            STRONG,
            LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
            STRONG,
            LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
            STRONG,
            LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
            STRONG,
         };
         T("gs batch: shader agx3_spectpr_scratch_size keeps strong barrier on G18G",
           link_ok && n == ARRAY_SIZE(exp_g18_spec) &&
              memcmp(r, exp_g18_spec, sizeof(exp_g18_spec)) == 0);
         hk_tess_batch_reset(g18_dir_spec);
      }
      {
         static struct hk_shader gs_vs_rq, gs_main_rq;
         gs_vs_rq.b.info.stats.instrs = gs_main_rq.b.info.stats.instrs = 2;
         gs_vs_rq.b.info.uses_ray_traversal = true;
         gs_main_rq.b.info.uses_ray_traversal = true;
         struct hk_cmd_buffer *gs_dir_rq = new_cmd();
         struct hk_cs *pre = open_pre_gfx(gs_dir_rq);
         cur_draw = 0;
         hk_launch_gs_batched(gs_dir_rq, NULL, &gs_vs_rq, NULL, &gs_main_rq,
                              agx_1d(64), agx_1d(32), wg);
         cur_draw = 1;
         hk_launch_gs_batched(gs_dir_rq, NULL, &gs_vs, NULL, &gs_main, agx_1d(64),
                              agx_1d(32), wg);
         cur_draw = 0;
         hk_tess_batch_flush(gs_dir_rq);
         n = decode(pre, r, MAX_RECORDS, &link_ok);
         const uint32_t exp_dir_rq[] = {
            LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
            WEAK,
            LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
            STRONG,
            LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
            WEAK,
            LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
            STRONG,
         };
         T("gs batch: direct ray-traversal draw keeps weak barrier and strong VS flush on G17P",
           link_ok && n == ARRAY_SIZE(exp_dir_rq) &&
              memcmp(r, exp_dir_rq, sizeof(exp_dir_rq)) == 0);
         hk_tess_batch_reset(gs_dir_rq);
      }
      {
         struct hk_cmd_buffer *fb2_cmd = new_cmd();
         hk_cmd_buffer_device(fb2_cmd)->perftest |= HK_PERF_FULLCDMBARRIER;
         struct hk_cs *fb2_pre = open_pre_gfx(fb2_cmd);
         record_draw(fb2_cmd, 0, 0);
         record_draw(fb2_cmd, 1, 0);
         hk_tess_batch_flush(fb2_cmd);
         n = decode(fb2_pre, r, MAX_RECORDS, &link_ok);
         T("FULLCDMBARRIER 2 draws on G17P keeps intra-stage weak + 5 strong flushes",
           link_ok && n == 18 && count(r, n, WEAK) == 4 &&
              count(r, n, STRONG) == 5);
         hk_tess_batch_reset(fb2_cmd);
      }

      hk_tess_batch_reset(gs_cmd);

      /* Conservative-mesh batching: 3 draws emit 1 batched prep (3 threads) ->
       * 1 strong flush -> 3 overlapping SW mesh launches -> 1 strong flush ->
       * 1 batched finish (3 threads) -> 1 strong flush -> 3 overlapping GS
       * launches -> 1 strong flush. */
      static struct hk_shader mc_mesh, mc_gs;
      mc_mesh.b.info.stats.instrs = mc_gs.b.info.stats.instrs = 2;
      const struct libagx_mesh_conservative_prep_job pj = {
         .params = 0x1000, .vp = 0x2000, .out_dispatch = 0x3000,
         .heap = 0x4000, .info = 0x5000,
      };
      const struct libagx_mesh_conservative_finish_job fj = {
         .draw_cmd = 0x6000, .vp = 0x2000, .p = 0x7000,
         .heap = 0x4000, .max_indices = 3, .shape_u32 = 0, .prim_u32 = 4,
      };
      struct hk_cmd_buffer *mc_cmd = new_cmd();
      struct hk_cs *mc_pre = open_pre_gfx(mc_cmd);
      for (unsigned d = 0; d < 3; ++d) {
         cur_draw = d;
         hk_launch_mesh_cons_batched(mc_cmd, &pj, &fj, &mc_mesh, &mc_gs,
                                     agx_grid_indirect_local(0x3000 + d * 64),
                                     agx_workgroup(32, 1, 1),
                                     agx_grid_indirect_local(0x7000 + d * 64));
      }
      cur_draw = 0;
      T("mesh_cons batch: pending before flush",
        mc_cmd->mesh_cons_batch.draws == 3 && mc_pre->stats.cmds == 0);

      /* Queueing a G17P mesh-skip job must NOT prematurely flush an open
       * conservative-mesh batch. */
      mc_cmd->state.g17p_mesh_skip_recording = true;
      struct hk_cs *skip_pre =
         hk_cmd_buffer_get_cs_general(mc_cmd, &mc_cmd->current_cs.pre_gfx, true);
      mc_cmd->state.g17p_mesh_skip_recording = false;
      T("mesh_cons batch: g17p_mesh_skip_recording does not flush",
        skip_pre == mc_pre && mc_cmd->mesh_cons_batch.draws == 3 &&
           mc_pre->stats.cmds == 0);

      precomp_log_count = 0;
      hk_tess_batch_flush(mc_cmd);
      n = decode(mc_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_mc[] = {
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_PREP,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_MESH,
         LAUNCH | (1u << 4) | HK_MESH_CONS_STAGE_MESH,
         LAUNCH | (2u << 4) | HK_MESH_CONS_STAGE_MESH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_FINISH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_MESH_CONS_STAGE_GS,
         LAUNCH | (2u << 4) | HK_MESH_CONS_STAGE_GS,
         STRONG,
      };
      T("mesh_cons batch: 3 draws splice into 4 stages with batched prep/finish",
        link_ok && mc_cmd->mesh_cons_batch.draws == 0 &&
           n == ARRAY_SIZE(exp_mc) && memcmp(r, exp_mc, sizeof(exp_mc)) == 0 &&
           precomp_log_count == 2 &&
           precomp_log_idx[0] == LIBAGX_MESH_CONSERVATIVE_PREP_BATCH &&
           precomp_log_threads[0] == 3 &&
           precomp_log_idx[1] == LIBAGX_MESH_CONSERVATIVE_FINISH_BATCH &&
           precomp_log_threads[1] == 3);

      /* Single draw uses the 1-thread prep/finish kernels directly without a
       * batch job upload. */
      struct hk_cmd_buffer *mc_one = new_cmd();
      struct hk_cs *mc_one_pre = open_pre_gfx(mc_one);
      cur_draw = 0;
      hk_launch_mesh_cons_batched(mc_one, &pj, &fj, &mc_mesh, &mc_gs,
                                  agx_grid_indirect_local(0x3000),
                                  agx_workgroup(32, 1, 1),
                                  agx_grid_indirect_local(0x7000));
      precomp_log_count = 0;
      hk_tess_batch_flush(mc_one);
      n = decode(mc_one_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_mc_one[] = {
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_PREP,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_MESH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_FINISH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_GS,
         STRONG,
      };
      T("mesh_cons batch: single draw uses single-job prep and finish",
        link_ok && n == ARRAY_SIZE(exp_mc_one) &&
           memcmp(r, exp_mc_one, sizeof(exp_mc_one)) == 0 &&
           precomp_log_count == 2 &&
           precomp_log_idx[0] == LIBAGX_MESH_CONSERVATIVE_PREP &&
           precomp_log_threads[0] == 1 &&
           precomp_log_idx[1] == LIBAGX_MESH_CONSERVATIVE_FINISH &&
           precomp_log_threads[1] == 1);

      /* High-scratch SW mesh keeps a weak ordering barrier before the next
       * draw while still sharing batched prep/finish and strong stage flushes. */
      static struct hk_shader mc_mesh_spill;
      mc_mesh_spill.b.info.stats.instrs = 2;
      mc_mesh_spill.b.info.scratch_size = HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
      struct hk_cmd_buffer *mc_spill = new_cmd();
      struct hk_cs *mc_spill_pre = open_pre_gfx(mc_spill);
      cur_draw = 0;
      hk_launch_mesh_cons_batched(mc_spill, &pj, &fj, &mc_mesh_spill, &mc_gs,
                                  agx_grid_indirect_local(0x3000),
                                  agx_workgroup(32, 1, 1),
                                  agx_grid_indirect_local(0x7000));
      cur_draw = 1;
      hk_launch_mesh_cons_batched(mc_spill, &pj, &fj, &mc_mesh, &mc_gs,
                                  agx_grid_indirect_local(0x3040),
                                  agx_workgroup(32, 1, 1),
                                  agx_grid_indirect_local(0x7040));
      cur_draw = 0;
      hk_tess_batch_flush(mc_spill);
      n = decode(mc_spill_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_mc_spill[] = {
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_PREP,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_MESH,
         WEAK,
         LAUNCH | (1u << 4) | HK_MESH_CONS_STAGE_MESH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_FINISH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_MESH_CONS_STAGE_GS,
         STRONG,
      };
      T("mesh_cons batch: high-scratch mesh keeps weak barrier before next draw",
        link_ok && n == ARRAY_SIZE(exp_mc_spill) &&
           memcmp(r, exp_mc_spill, sizeof(exp_mc_spill)) == 0);

      T("mesh_cons batch: eligibility rejects task, ray traversal, non-AGX3BC",
        hk_mesh_cons_batchable(AGX_CHIP_G17P, false, false) &&
           hk_mesh_cons_batchable(AGX_CHIP_G16G, false, false) &&
           hk_mesh_cons_batchable(AGX_CHIP_G17S, false, false) &&
           !hk_mesh_cons_batchable(AGX_CHIP_G17P, true, false) &&
           !hk_mesh_cons_batchable(AGX_CHIP_G17P, false, true) &&
           !hk_mesh_cons_batchable(AGX_CHIP_G13G, false, false) &&
           !hk_mesh_cons_batchable(AGX_CHIP_G18G, false, false));

      hk_tess_batch_reset(mc_spill);
      hk_tess_batch_reset(mc_one);
      hk_tess_batch_reset(mc_cmd);
   }

   /* G18G (AGX3D) direct tessellation and direct GS batching:
    * - inline flags=5 barriers are dropped between overlapping launches within
    *   a stage and preserved at stage boundaries (5 strong flushes, 0 weak).
    * - high-scratch shaders keep their trailing strong barrier.
    * - batches > HK_AGX3D_BATCH_LAUNCHES-1 auto-flush and rotate pre_gfx streams
    *   without chunk links or exceeding HK_AGX3D_BATCH_LAUNCHES per stream. */
   {
      struct hk_cmd_buffer *g18_cmd = new_cmd();
      hk_cmd_buffer_device(g18_cmd)->dev.chip = AGX_CHIP_G18G;
      struct hk_cs *g18_pre = open_pre_gfx(g18_cmd);
      g18_dispatches = 0;
      for (unsigned d = 0; d < 3; ++d)
         record_draw(g18_cmd, d, 0);
      hk_tess_batch_flush(g18_cmd);
      n = decode(g18_pre, r, MAX_RECORDS, &link_ok);
      T("G18G 3 draws: stage-major with 5 strong flushes and merged resources",
        link_ok && !g18_pre->stream_linked && g18_dispatches == 6 &&
           g18_pre->stats.cmds == tess_direct_expected_cmds(3, 0) &&
           g18_pre->g18_compute_resources.registers_16 ==
              16u + HK_TESS_STAGE_TESSELLATE &&
           stage_major_ex(r, n, 0, 3, 0, false) &&
           count(r, n, STRONG) == 5 && count(r, n, WEAK) == 0);
      hk_tess_batch_reset(g18_cmd);

      /* G18G HK_AGX3D_BATCH_LAUNCHES + 6 tessellation draws: auto-flushes at
       * HK_AGX3D_BATCH_LAUNCHES - 1 draws and rotates unlinked pre_gfx streams
       * within HK_AGX3D_BATCH_LAUNCHES each (packing 63 COUNT + 1 batched
       * PREFIX_SUM into one 64-launch stream). */
      const unsigned g18_draws = HK_AGX3D_BATCH_LAUNCHES + 6;
      struct hk_cmd_buffer *g18_big = new_cmd();
      hk_cmd_buffer_device(g18_big)->dev.chip = AGX_CHIP_G18G;
      open_pre_gfx(g18_big);
      for (unsigned d = 0; d < g18_draws; ++d)
         record_draw(g18_big, d, 0);
      hk_tess_batch_flush(g18_big);
      unsigned total_cmds = 0, total_recs = 0, streams = 0;
      bool bounds_ok = true;
      list_for_each_entry(struct hk_cs, s, &g18_big->control_streams, node) {
         streams++;
         bounds_ok &= !s->stream_linked && s->stats.cmds > 0 &&
                      s->stats.cmds <= HK_AGX3D_BATCH_LAUNCHES;
         total_cmds += s->stats.cmds;
         unsigned k = decode(s, r + total_recs, MAX_RECORDS - total_recs, &link_ok);
         bounds_ok &= link_ok;
         total_recs += k;
      }
      const unsigned first_batch = HK_AGX3D_BATCH_LAUNCHES - 1;
      const unsigned second_batch = g18_draws - first_batch;
      const unsigned first_cmds = tess_direct_expected_cmds(first_batch, 0);
      const unsigned second_cmds = tess_direct_expected_cmds(second_batch, 0);
      const unsigned first_recs = first_cmds + 5;
      const unsigned second_recs = second_cmds + 5;
      T("G18G cap+6 draws: auto-flush + pre_gfx rotation within HK_AGX3D_BATCH_LAUNCHES",
        bounds_ok && streams == 5 && total_cmds == first_cmds + second_cmds &&
           total_recs == first_recs + second_recs &&
           stage_major_ex(r, first_recs, 0, first_batch, 0, false) &&
           stage_major_ex(r + first_recs, total_recs - first_recs, first_batch,
                          second_batch, 0, false));
      hk_tess_batch_reset(g18_big);

      /* G18G direct GS batching (low-scratch overlaps, high-scratch keeps STRONG). */
      struct hk_cmd_buffer *g18_gs = new_cmd();
      hk_cmd_buffer_device(g18_gs)->dev.chip = AGX_CHIP_G18G;
      struct hk_cs *g18_gs_pre = open_pre_gfx(g18_gs);
      static struct hk_shader g18_vs, g18_main, g18_vs_spill;
      g18_vs.b.info.stats.instrs = g18_main.b.info.stats.instrs =
         g18_vs_spill.b.info.stats.instrs = 2;
      g18_vs_spill.b.info.scratch_size = HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
      const struct agx_workgroup wg = agx_workgroup(64, 1, 1);
      g18_dispatches = 0;
      cur_draw = 0;
      hk_launch_gs_batched(g18_gs, NULL, &g18_vs_spill, NULL, &g18_main,
                           agx_1d(64), agx_1d(32), wg);
      cur_draw = 1;
      hk_launch_gs_batched(g18_gs, NULL, &g18_vs, NULL, &g18_main,
                           agx_1d(64), agx_1d(32), wg);
      cur_draw = 2;
      hk_launch_gs_batched(g18_gs, NULL, &g18_vs, NULL, &g18_main,
                           agx_1d(64), agx_1d(32), wg);
      cur_draw = 0;
      hk_tess_batch_flush(g18_gs);
      n = decode(g18_gs_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_g18_gs[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         STRONG,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_VS,
         STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_GS,
         STRONG,
      };
      T("G18G direct GS batch: high-scratch VS keeps STRONG, low-scratch overlaps",
        link_ok && !g18_gs_pre->stream_linked && g18_dispatches == 6 &&
           n == ARRAY_SIZE(exp_g18_gs) &&
           memcmp(r, exp_g18_gs, sizeof(exp_g18_gs)) == 0);
      hk_tess_batch_reset(g18_gs);

      /* G18G HK_AGX3D_BATCH_LAUNCHES direct GS draws pack into exactly 2
       * unlinked HK_AGX3D_BATCH_LAUNCHES-launch streams (one VS + one GS
       * launch per draw, HK_AGX3D_BATCH_LAUNCHES / 2 draws per stream)
       * instead of rotating between stages. */
      struct hk_cmd_buffer *g18_gs64 = new_cmd();
      hk_cmd_buffer_device(g18_gs64)->dev.chip = AGX_CHIP_G18G;
      open_pre_gfx(g18_gs64);
      for (unsigned d = 0; d < HK_AGX3D_BATCH_LAUNCHES; ++d) {
         cur_draw = d;
         hk_launch_gs_batched(g18_gs64, NULL, &g18_vs, NULL, &g18_main,
                              agx_1d(64), agx_1d(32), wg);
      }
      cur_draw = 0;
      hk_tess_batch_flush(g18_gs64);
      unsigned gs_streams = 0, gs_cmds = 0;
      bool gs_bounds = true;
      list_for_each_entry(struct hk_cs, s, &g18_gs64->control_streams, node) {
         gs_streams++;
         gs_bounds &= !s->stream_linked && s->stats.cmds == HK_AGX3D_BATCH_LAUNCHES;
         gs_cmds += s->stats.cmds;
      }
      T("G18G cap direct GS draws pack into 2x cap-launch streams",
        gs_bounds && gs_streams == 2 && gs_cmds == 2 * HK_AGX3D_BATCH_LAUNCHES);
      hk_tess_batch_reset(g18_gs64);
   }

   /* Merging tessellation stages into an open pre_gfx stream that already
    * carries pending G17P indirect mesh tail-skip jobs or robust-index jobs
    * (from a later draw in the same render pass) must succeed and preserve
    * those pending jobs on the destination stream (mesa#4032). */
   {
      struct hk_cmd_buffer *mp_cmd = new_cmd();
      struct hk_cs *mp_pre = open_pre_gfx(mp_cmd);
      record_draw(mp_cmd, 0, 0);
      mp_pre->g17p_mesh_skip_pending.count = 2;
      /* Direct hk_cs_merge_cdm() call under #undef NDEBUG as well as via
       * hk_tess_batch_flush(). */
      struct hk_cs *side = hk_cs_create(mp_cmd, true);
      put(side, LAUNCH);
      side->stats.cmds = 1;
      T("direct hk_cs_merge_cdm keeps a->g17p_mesh_skip_pending",
        hk_cs_merge_cdm(mp_pre, side) &&
           mp_pre->g17p_mesh_skip_pending.count == 2);
      hk_cs_destroy(side);
      hk_tess_batch_flush(mp_cmd);
      n = decode(mp_pre, r, MAX_RECORDS, &link_ok);
      T("pre_gfx with g17p_mesh_skip_pending merges stages and keeps count",
        link_ok && mp_pre->g17p_mesh_skip_pending.count == 2 &&
           mp_pre->stats.cmds == 6 && mp_cmd->tess_batch.draws == 0);
      mp_pre->g17p_mesh_skip_pending.count = 0;
      hk_tess_batch_reset(mp_cmd);
   }
   {
      struct hk_cmd_buffer *rp_cmd = new_cmd();
      struct hk_cs *rp_pre = open_pre_gfx(rp_cmd);
      record_draw(rp_cmd, 0, 0);
      rp_pre->robust_index_pending.count = 3;
      struct hk_cs *side = hk_cs_create(rp_cmd, true);
      put(side, LAUNCH);
      side->stats.cmds = 1;
      T("direct hk_cs_merge_cdm keeps a->robust_index_pending",
        hk_cs_merge_cdm(rp_pre, side) &&
           rp_pre->robust_index_pending.count == 3);
      hk_cs_destroy(side);
      hk_tess_batch_flush(rp_cmd);
      n = decode(rp_pre, r, MAX_RECORDS, &link_ok);
      T("pre_gfx with robust_index_pending merges stages and keeps count",
        link_ok && rp_pre->robust_index_pending.count == 3 &&
           rp_pre->stats.cmds == 6 && rp_cmd->tess_batch.draws == 0);
      rp_pre->robust_index_pending.count = 0;
      hk_tess_batch_reset(rp_cmd);
   }

   /* Indirect tessellation batching across AGX3B/C (G17P, M5, G15G) and AGX2:
    * - Single draw uses single-job setup and prefix-sum kernels.
    * - Multi-draw batches setup (1024/chunk) and prefix-sum (4096/chunk),
    *   strong-flushes SETUP and TESSELLATE, weak-barriers internal stages on
    *   coherent single-die AGX3B/C, and checks exact uploaded job fields.
    * - Mixed direct + indirect batches keep a WEAK barrier at mode transitions.
    * - G15G keeps trailing barriers intact on indirect COUNT/TESSELLATE.
    * - AGX2 overlaps launches within each stage with 1 0x1ff flush per stage.
    * - DGC dgc_patch_pending stays deferred during batch recording and flushes
    *   once before stage 0. */
   {
      /* 1 indirect draw -> single-job setup & prefix-sum */
      struct hk_cmd_buffer *ind1 = new_cmd();
      struct hk_cs *ind1_pre = open_pre_gfx(ind1);
      precomp_log_count = 0;
      record_indirect_draw(ind1, 0);
      cur_draw = 0;
      hk_tess_batch_flush(ind1);
      n = decode(ind1_pre, r, MAX_RECORDS, &link_ok);
      T("indirect tess 1 draw: single-job setup and prefix-sum, 2 STRONG + 4 WEAK",
        link_ok && stage_major_indirect(r, n, 0, 1, true) &&
           count(r, n, STRONG) == 2 && count(r, n, WEAK) == 4 &&
           precomp_log_count == 4 &&
           precomp_log_idx[2] == LIBAGX_TESS_SETUP_INDIRECT &&
           precomp_log_threads[2] == 1 &&
           precomp_log_idx[3] == LIBAGX_PREFIX_SUM_TESS(0) &&
           precomp_log_threads[3] == 1024);
      hk_tess_batch_reset(ind1);

      /* 3 indirect draws on G17P + verify uploaded job ABI */
      struct hk_cmd_buffer *ind3 = new_cmd();
      struct hk_cs *ind3_pre = open_pre_gfx(ind3);
      precomp_log_count = 0;
      last_tess_setup_batch_jobs = 0;
      last_tess_setup_batch_count = 0;
      last_tess_prefix_batch_params = 0;
      last_tess_prefix_batch_count = 0;
      for (unsigned d = 0; d < 3; ++d)
         record_indirect_draw(ind3, d);
      cur_draw = 0;
      hk_tess_batch_flush(ind3);
      n = decode(ind3_pre, r, MAX_RECORDS, &link_ok);
      bool jobs_ok =
         last_tess_setup_batch_jobs != 0 && last_tess_setup_batch_count == 3 &&
         last_tess_prefix_batch_params != 0 &&
         last_tess_prefix_batch_count == 3;
      if (jobs_ok) {
         const struct libagx_tess_setup_indirect_job *jobs =
            (const struct libagx_tess_setup_indirect_job *)(uintptr_t)
               last_tess_setup_batch_jobs;
         const uint64_t *ps_params =
            (const uint64_t *)(uintptr_t)last_tess_prefix_batch_params;
         for (unsigned d = 0; d < 3; ++d) {
            jobs_ok &= jobs[d].p == 0x90000000ull + (uint64_t)d * 128ull &&
                       jobs[d].grids == 0xa0000000ull + (uint64_t)d * 72ull &&
                       jobs[d].vp == 0xb0000000ull + (uint64_t)d * 64ull &&
                       jobs[d].indirect == 0xc0000000ull + (uint64_t)d * 20ull &&
                       jobs[d].in_index_buffer == 0xd0000000ull &&
                       jobs[d].in_index_buffer_range_el == 1024u + d &&
                       jobs[d].in_index_size_B == 4u &&
                       jobs[d].vertex_outputs == 0x3ull &&
                       ps_params[d] == jobs[d].p;
         }
      }
      T("indirect tess 3 draws (G17P): batched setup + prefix-sum, 2 STRONG + 4 WEAK, ABI exact",
        link_ok && jobs_ok && stage_major_indirect(r, n, 0, 3, true) &&
           count(r, n, STRONG) == 2 && count(r, n, WEAK) == 4 &&
           ind3_pre->stats.cmds == 14 &&
           precomp_log_count == 8 &&
           precomp_log_idx[6] == LIBAGX_TESS_SETUP_INDIRECT_BATCH &&
           precomp_log_threads[6] == 3 &&
           precomp_log_idx[7] == LIBAGX_PREFIX_SUM_TESS_BATCH &&
           precomp_log_threads[7] == 3072);
      hk_tess_batch_reset(ind3);

      /* Multi-chunk indirect tessellation (1500 draws -> 2 SETUP chunks 1024+476,
       * 1 PREFIX_SUM chunk 1500*1024) */
      struct hk_cmd_buffer *ind_big = new_cmd();
      struct hk_cs *ind_big_pre = open_pre_gfx(ind_big);
      for (unsigned d = 0; d < 1500; ++d)
         record_indirect_draw(ind_big, d);
      precomp_log_count = 0;
      cur_draw = 0;
      hk_tess_batch_flush(ind_big);
      n = decode(ind_big_pre, r, MAX_RECORDS, &link_ok);
      T("indirect tess 1500 draws: 2 overlapping setup chunks (1024+476) + 1 prefix-sum chunk",
        link_ok && stage_major_indirect(r, n, 0, 1500, true) &&
           count(r, n, STRONG) == 2 && count(r, n, WEAK) == 4 &&
           precomp_log_count == 3 &&
           precomp_log_idx[0] == LIBAGX_TESS_SETUP_INDIRECT_BATCH &&
           precomp_log_threads[0] == 1024 &&
           precomp_log_idx[1] == LIBAGX_TESS_SETUP_INDIRECT_BATCH &&
           precomp_log_threads[1] == 476 &&
           precomp_log_idx[2] == LIBAGX_PREFIX_SUM_TESS_BATCH &&
           precomp_log_threads[2] == 1500u * 1024u);
      hk_tess_batch_reset(ind_big);

      /* M5 (G17S) indirect tessellation */
      struct hk_cmd_buffer *m5_ind = new_cmd();
      hk_cmd_buffer_device(m5_ind)->dev.chip = AGX_CHIP_G17S;
      struct hk_cs *m5_ind_pre = open_pre_gfx(m5_ind);
      m5_dispatches = 0;
      for (unsigned d = 0; d < 3; ++d)
         record_indirect_draw(m5_ind, d);
      cur_draw = 0;
      hk_tess_batch_flush(m5_ind);
      n = decode(m5_ind_pre, r, MAX_RECORDS, &link_ok);
      T("indirect tess 3 draws (M5 G17S): m5_native + 2 STRONG + 4 WEAK",
        link_ok && m5_dispatches == 6 &&
           stage_major_indirect(r, n, 0, 3, true) &&
           count(r, n, STRONG) == 2 && count(r, n, WEAK) == 4);
      hk_tess_batch_reset(m5_ind);

      /* G15G indirect tessellation: VS/TCS overlap, COUNT/TESSELLATE keep
       * trailing barriers intact for G15 hk_dispatch_precomp_g17p(). */
      struct hk_cmd_buffer *g15_ind = new_cmd();
      hk_cmd_buffer_device(g15_ind)->dev.chip = AGX_CHIP_G15G;
      struct hk_cs *g15_pre = open_pre_gfx(g15_ind);
      for (unsigned d = 0; d < 3; ++d)
         record_indirect_draw(g15_ind, d);
      cur_draw = 0;
      hk_tess_batch_flush(g15_ind);
      n = decode(g15_pre, r, MAX_RECORDS, &link_ok);
      /* On G15G: agx_chip_cdm_pure_ssbo_weak() is true, so SETUP -> STRONG,
       * VS (3 overlapped) -> WEAK, TCS (3 overlapped) -> WEAK,
       * COUNT (3 non-overlapped; G15 upgrades barrier before draw 1 & 2 to
       * STRONG and keeps WEAK after draw 2) -> 2 STRONG + 1 WEAK,
       * PREFIX_SUM -> WEAK, TESSELLATE (3 non-overlapped) -> 3 STRONG. */
      T("indirect tess 3 draws (G15G): no dropped barrier before indirect precomp",
        link_ok && g15_pre->stats.cmds == 14 && count(r, n, WEAK) == 4 &&
           count(r, n, STRONG) == 6);
      hk_tess_batch_reset(g15_ind);

      /* Dual-die G17D indirect tessellation keeps all 6 strong flushes. */
      struct hk_cmd_buffer *g17d_ind = new_cmd();
      hk_cmd_buffer_device(g17d_ind)->dev.chip = AGX_CHIP_G17D;
      struct hk_cs *g17d_pre = open_pre_gfx(g17d_ind);
      for (unsigned d = 0; d < 3; ++d)
         record_indirect_draw(g17d_ind, d);
      cur_draw = 0;
      hk_tess_batch_flush(g17d_ind);
      n = decode(g17d_pre, r, MAX_RECORDS, &link_ok);
      T("indirect tess 3 draws (dual-die G17D): 6 STRONG, 0 WEAK",
        link_ok && stage_major_indirect(r, n, 0, 3, false) &&
           count(r, n, STRONG) == 6 && count(r, n, WEAK) == 0);
      hk_tess_batch_reset(g17d_ind);

      /* Mixed direct + indirect tessellation batch on G17P:
       * direct(0), direct(1), indirect(2), indirect(3), direct(4)
       * Mode transitions preserve WEAK; same-mode draws overlap. */
      struct hk_cmd_buffer *mix_t = new_cmd();
      struct hk_cs *mix_t_pre = open_pre_gfx(mix_t);
      record_draw(mix_t, 0, 0);
      record_draw(mix_t, 1, 0);
      record_indirect_draw(mix_t, 2);
      record_indirect_draw(mix_t, 3);
      record_draw(mix_t, 4, 0);
      precomp_log_count = 0;
      cur_draw = 0;
      hk_tess_batch_flush(mix_t);
      n = decode(mix_t_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_mix_t[] = {
         LAUNCH | (0u << 4) | HK_TESS_STAGE_SETUP, STRONG,
         LAUNCH | (0u << 4) | HK_TESS_STAGE_VS,
         LAUNCH | (1u << 4) | HK_TESS_STAGE_VS, WEAK,
         LAUNCH | (2u << 4) | HK_TESS_STAGE_VS,
         LAUNCH | (3u << 4) | HK_TESS_STAGE_VS, WEAK,
         LAUNCH | (4u << 4) | HK_TESS_STAGE_VS, WEAK,
         LAUNCH | (0u << 4) | HK_TESS_STAGE_TCS,
         LAUNCH | (1u << 4) | HK_TESS_STAGE_TCS, WEAK,
         LAUNCH | (2u << 4) | HK_TESS_STAGE_TCS,
         LAUNCH | (3u << 4) | HK_TESS_STAGE_TCS, WEAK,
         LAUNCH | (4u << 4) | HK_TESS_STAGE_TCS, WEAK,
         LAUNCH | (0u << 4) | HK_TESS_STAGE_COUNT,
         LAUNCH | (1u << 4) | HK_TESS_STAGE_COUNT, WEAK,
         LAUNCH | (2u << 4) | HK_TESS_STAGE_COUNT,
         LAUNCH | (3u << 4) | HK_TESS_STAGE_COUNT, WEAK,
         LAUNCH | (4u << 4) | HK_TESS_STAGE_COUNT, WEAK,
         LAUNCH | (0u << 4) | HK_TESS_STAGE_PREFIX_SUM, WEAK,
         LAUNCH | (0u << 4) | HK_TESS_STAGE_TESSELLATE,
         LAUNCH | (1u << 4) | HK_TESS_STAGE_TESSELLATE, WEAK,
         LAUNCH | (2u << 4) | HK_TESS_STAGE_TESSELLATE,
         LAUNCH | (3u << 4) | HK_TESS_STAGE_TESSELLATE, WEAK,
         LAUNCH | (4u << 4) | HK_TESS_STAGE_TESSELLATE, STRONG,
      };
      T("mixed direct+indirect tess batch keeps WEAK only at direct<->indirect transitions",
        link_ok && n == ARRAY_SIZE(exp_mix_t) &&
           memcmp(r, exp_mix_t, sizeof(exp_mix_t)) == 0 &&
           precomp_log_count == 2 &&
           precomp_log_idx[0] == LIBAGX_TESS_SETUP_INDIRECT_BATCH &&
           precomp_log_threads[0] == 2 &&
           precomp_log_idx[1] == LIBAGX_PREFIX_SUM_TESS_BATCH &&
           precomp_log_threads[1] == 5120);
      hk_tess_batch_reset(mix_t);

      /* Mixed low-scratch direct + indirect GS batch on G17P:
       * direct(0) -> indirect(1) -> indirect(2) -> direct(3) */
      static struct hk_shader mg_vs, mg_main, mg_vs_img;
      mg_vs.b.info.stats.instrs = mg_main.b.info.stats.instrs =
         mg_vs_img.b.info.stats.instrs = 2;
      mg_vs_img.info.writes_images = true;
      const struct libagx_gs_setup_indirect_args gsi = {0};
      const struct agx_workgroup wg = agx_workgroup(64, 1, 1);
      struct hk_cmd_buffer *mg = new_cmd();
      struct hk_cs *mg_pre = open_pre_gfx(mg);
      cur_draw = 0;
      hk_launch_gs_batched(mg, NULL, &mg_vs, NULL, &mg_main, agx_1d(64), agx_1d(32),
                           wg);
      cur_draw = 1;
      hk_launch_gs_batched(mg, &gsi, &mg_vs, NULL, &mg_main,
                           agx_grid_indirect_local(0x1000),
                           agx_grid_indirect_local(0x2000), wg);
      cur_draw = 2;
      hk_launch_gs_batched(mg, &gsi, &mg_vs, NULL, &mg_main,
                           agx_grid_indirect_local(0x1040),
                           agx_grid_indirect_local(0x2040), wg);
      cur_draw = 3;
      hk_launch_gs_batched(mg, NULL, &mg_vs, NULL, &mg_main, agx_1d(64), agx_1d(32),
                           wg);
      cur_draw = 0;
      hk_tess_batch_flush(mg);
      n = decode(mg_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_mg[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_SETUP, STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS, WEAK,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_VS, WEAK,
         LAUNCH | (3u << 4) | HK_GS_STAGE_VS, WEAK,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS, WEAK,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_GS, WEAK,
         LAUNCH | (3u << 4) | HK_GS_STAGE_GS, STRONG,
      };
      T("mixed direct+indirect GS batch keeps WEAK at direct<->indirect transitions",
        link_ok && n == ARRAY_SIZE(exp_mg) &&
           memcmp(r, exp_mg, sizeof(exp_mg)) == 0);
      hk_tess_batch_reset(mg);

      /* GS conservative fallback: writes_images VS keeps STRONG after VS */
      struct hk_cmd_buffer *gs_img = new_cmd();
      struct hk_cs *gs_img_pre = open_pre_gfx(gs_img);
      cur_draw = 0;
      hk_launch_gs_batched(gs_img, NULL, &mg_vs_img, NULL, &mg_main, agx_1d(64),
                           agx_1d(32), wg);
      cur_draw = 1;
      hk_launch_gs_batched(gs_img, NULL, &mg_vs, NULL, &mg_main, agx_1d(64),
                           agx_1d(32), wg);
      cur_draw = 0;
      hk_tess_batch_flush(gs_img);
      n = decode(gs_img_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_gs_img[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS, STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS, STRONG,
      };
      T("gs batch: writes_images VS keeps strong flush between VS and GS",
        link_ok && n == ARRAY_SIZE(exp_gs_img) &&
           memcmp(r, exp_gs_img, sizeof(exp_gs_img)) == 0);
      hk_tess_batch_reset(gs_img);

      /* AGX2 (M1/M2 G13G): direct tess, indirect tess, direct+indirect GS,
       * high-scratch guard, FULLCDMBARRIER, and pre-existing cdm_flush_pending. */
      struct hk_cmd_buffer *a2_dir = new_cmd();
      hk_cmd_buffer_device(a2_dir)->dev.chip = AGX_CHIP_G13G;
      struct hk_cs *a2_dir_pre = open_pre_gfx(a2_dir);
      agx2_dispatches = 0;
      for (unsigned d = 0; d < 3; ++d)
         record_draw(a2_dir, d, 0);
      cur_draw = 0;
      hk_tess_batch_flush(a2_dir);
      n = decode(a2_dir_pre, r, MAX_RECORDS, &link_ok);
      T("AGX2 direct tess 3 draws: 5 STRONG flushes, overlapping launches per stage",
        link_ok && agx2_dispatches == 6 &&
           stage_major_ex(r, n, 0, 3, 0, false) &&
           count(r, n, STRONG) == 5 && count(r, n, WEAK) == 0 &&
           !a2_dir_pre->cdm_flush_pending);
      hk_tess_batch_reset(a2_dir);

      struct hk_cmd_buffer *a2_ind = new_cmd();
      hk_cmd_buffer_device(a2_ind)->dev.chip = AGX_CHIP_G13G;
      struct hk_cs *a2_ind_pre = open_pre_gfx(a2_ind);
      /* Simulate prior overlapped pre_gfx work with deferred 0x1ff pending */
      put(a2_ind_pre, OTHER);
      a2_ind_pre->stats.cmds++;
      a2_ind_pre->cdm_flush_pending = true;
      agx2_dispatches = 0;
      for (unsigned d = 0; d < 3; ++d)
         record_indirect_draw(a2_ind, d);
      cur_draw = 0;
      hk_tess_batch_flush(a2_ind);
      n = decode(a2_ind_pre, r, MAX_RECORDS, &link_ok);
      T("AGX2 indirect tess 3 draws: flushes prior pending 0x1ff + 6 STRONG flushes",
        link_ok && agx2_dispatches == 6 && n > 2 && r[0] == OTHER &&
           r[1] == STRONG &&
           stage_major_indirect(r + 2, n - 2, 0, 3, false) &&
           !a2_ind_pre->cdm_flush_pending);
      hk_tess_batch_reset(a2_ind);

      struct hk_cmd_buffer *a2_gs = new_cmd();
      hk_cmd_buffer_device(a2_gs)->dev.chip = AGX_CHIP_G13G;
      struct hk_cs *a2_gs_pre = open_pre_gfx(a2_gs);
      static struct hk_shader a2_spill;
      a2_spill.b.info.stats.instrs = 2;
      a2_spill.b.info.scratch_size = HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
      cur_draw = 0;
      hk_launch_gs_batched(a2_gs, &gsi, &mg_vs, NULL, &mg_main,
                           agx_grid_indirect_local(0x1000),
                           agx_grid_indirect_local(0x2000), wg);
      cur_draw = 1;
      hk_launch_gs_batched(a2_gs, &gsi, &a2_spill, NULL, &mg_main,
                           agx_grid_indirect_local(0x1040),
                           agx_grid_indirect_local(0x2040), wg);
      cur_draw = 2;
      hk_launch_gs_batched(a2_gs, &gsi, &mg_vs, NULL, &mg_main,
                           agx_grid_indirect_local(0x1080),
                           agx_grid_indirect_local(0x2080), wg);
      cur_draw = 0;
      hk_tess_batch_flush(a2_gs);
      n = decode(a2_gs_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_a2_gs[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_SETUP, STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS, STRONG,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS, STRONG,
         LAUNCH | (2u << 4) | HK_GS_STAGE_VS, STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_GS, STRONG,
      };
      T("AGX2 indirect GS: high-scratch VS isolates with 0x1ff, low-scratch GS overlaps",
        link_ok && n == ARRAY_SIZE(exp_a2_gs) &&
           memcmp(r, exp_a2_gs, sizeof(exp_a2_gs)) == 0 &&
           !a2_gs_pre->cdm_flush_pending && a2_gs_pre->scratch.cs.main);
      hk_tess_batch_reset(a2_gs);

      /* AGX2 transform feedback: independent blocks take three flushes, but a
       * second draw in one block continues where the first ended. */
      struct hk_cmd_buffer *a2_xfb = new_cmd();
      hk_cmd_buffer_device(a2_xfb)->dev.chip = AGX_CHIP_G13G;
      struct hk_cs *a2_xfb_pre = open_pre_gfx(a2_xfb);
      static struct hk_shader a2_pre_gs;
      a2_pre_gs.b.info.stats.instrs = 2;
      for (unsigned d = 0; d < 2; ++d) {
         cur_draw = d;
         hk_gs_batch_copy_xfb_counters(a2_xfb, HK_GS_STAGE_VS, 4, 0x3000);
         hk_launch_gs_batched(a2_xfb, NULL, &mg_vs, &a2_pre_gs, &mg_main,
                              agx_1d(64), agx_1d(64), wg);
         hk_gs_batch_copy_xfb_counters(a2_xfb, HK_GS_STAGE_GS, 1, 0x4000);
         a2_xfb->gs_batch.xfb_draw = false;
      }
      hk_tess_batch_flush(a2_xfb);
      n = decode(a2_xfb_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_a2_xfb[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS, STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_XFB,
         LAUNCH | (1u << 4) | HK_GS_STAGE_XFB, STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS, STRONG,
      };
      T("AGX2 transform feedback: independent blocks overlap",
        link_ok && n == ARRAY_SIZE(exp_a2_xfb) &&
           memcmp(r, exp_a2_xfb, sizeof(exp_a2_xfb)) == 0 &&
           !a2_xfb->gs_batch.xfb && !a2_xfb_pre->cdm_flush_pending);
      hk_tess_batch_reset(a2_xfb);

      struct hk_cmd_buffer *a2_seq = new_cmd();
      hk_cmd_buffer_device(a2_seq)->dev.chip = AGX_CHIP_G13G;
      struct hk_cs *a2_seq_pre = open_pre_gfx(a2_seq);
      for (unsigned d = 0; d < 2; ++d) {
         cur_draw = d;
         hk_launch_gs_batched(a2_seq, NULL, &mg_vs, &a2_pre_gs, &mg_main,
                              agx_1d(64), agx_1d(64), wg);
      }
      hk_tess_batch_flush(a2_seq);
      n = decode(a2_seq_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_a2_seq[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS, STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_XFB, STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS, STRONG,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS, STRONG,
         LAUNCH | (1u << 4) | HK_GS_STAGE_XFB, STRONG,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS, STRONG,
      };
      T("AGX2 transform feedback: draws of one block stay in order",
        link_ok && n == ARRAY_SIZE(exp_a2_seq) &&
           memcmp(r, exp_a2_seq, sizeof(exp_a2_seq)) == 0);
      hk_tess_batch_reset(a2_seq);

      /* A counter load must not wait for a draw: a barrier may follow it. */
      struct hk_cmd_buffer *a2_load = new_cmd();
      hk_cmd_buffer_device(a2_load)->dev.chip = AGX_CHIP_G13G;
      struct hk_cs *a2_load_pre = open_pre_gfx(a2_load);
      cur_draw = 0;
      hk_gs_batch_copy_xfb_counters(a2_load, HK_GS_STAGE_VS, 4, 0x3000);
      T("AGX2 transform feedback: a counter load alone is pending work",
        a2_load->gs_batch.xfb && a2_load->gs_batch.draws &&
           !a2_load->gs_batch.stages[HK_GS_STAGE_XFB]);
      hk_tess_batch_flush(a2_load);
      n = decode(a2_load_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_a2_load[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS, STRONG,
      };
      T("AGX2 transform feedback: a counter load alone is flushed",
        link_ok && n == ARRAY_SIZE(exp_a2_load) &&
           memcmp(r, exp_a2_load, sizeof(exp_a2_load)) == 0 &&
           !a2_load->gs_batch.xfb && !a2_load->gs_batch.draws);
      hk_tess_batch_reset(a2_load);

      /* DGC dgc_patch_pending stays deferred during tess/GS/mesh_cons recording
       * and flushes once + materializes its visibility barrier before stage 0. */
      struct hk_cmd_buffer *dgc_cmd = new_cmd();
      struct hk_cs *dgc_pre = open_pre_gfx(dgc_cmd);
      dgc_patch_flushes = 0;
      dgc_pre->dgc_patch_pending.count = 4;
      dgc_cmd->tess_batch.recording = true;
      T("DGC patch_pending deferred while tess_batch.recording",
        open_pre_gfx(dgc_cmd) == dgc_pre &&
           dgc_pre->dgc_patch_pending.count == 4 && dgc_patch_flushes == 0);
      dgc_cmd->tess_batch.recording = false;
      dgc_cmd->gs_batch.recording = true;
      T("DGC patch_pending deferred while gs_batch.recording",
        open_pre_gfx(dgc_cmd) == dgc_pre &&
           dgc_pre->dgc_patch_pending.count == 4 && dgc_patch_flushes == 0);
      dgc_cmd->gs_batch.recording = false;
      dgc_cmd->mesh_cons_batch.recording = true;
      T("DGC patch_pending deferred while mesh_cons_batch.recording",
        open_pre_gfx(dgc_cmd) == dgc_pre &&
           dgc_pre->dgc_patch_pending.count == 4 && dgc_patch_flushes == 0);
      dgc_cmd->mesh_cons_batch.recording = false;

      for (unsigned d = 0; d < 3; ++d)
         record_indirect_draw(dgc_cmd, d);
      cur_draw = 0;
      hk_tess_batch_flush(dgc_cmd);
      n = decode(dgc_pre, r, MAX_RECORDS, &link_ok);
      T("DGC patch_pending flushed once with STRONG barrier strictly before stage 0",
        link_ok && dgc_patch_flushes == 1 &&
           dgc_pre->dgc_patch_pending.count == 0 &&
           !dgc_pre->pending_dgc_prep_flush && n > 2 && r[0] == OTHER &&
           r[1] == STRONG &&
           stage_major_indirect(r + 2, n - 2, 0, 3, true));
      hk_tess_batch_reset(dgc_cmd);
   }

   for (unsigned i = 0; i < nchunks; ++i)
      free(chunks[i]);

   printf("%u/%u passed\n", tests - failures, tests);
   return failures ? 1 : 0;
}

/* Paths these fixtures never take. */
void
hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why)
{
   (void)cmd;
   (void)why;
   abort();
}

void
hk_reserve_scratch_slow(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s)
{
   (void)cmd;
   (void)s;
   cs->scratch.cs.main = true;
}

void
hk_sync_check_cs(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

void
hk_sync_flush_lead_timestamp(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

void
hk_sync_flush_stamp_copies_as_carriers(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

bool
hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_sync_stream_created(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       struct hk_cs **slot, bool compute)
{
   (void)cmd;
   (void)cs;
   (void)slot;
   (void)compute;
}

void
hk_sync_promote_heap_reset(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

void
hk_sync_promote_robust_index_pre_gfx(struct hk_cmd_buffer *cmd,
                                     struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

void
hk_flush_query_resets(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* The depth value tracking counts here; nothing reads the counters. */
uint32_t hk_zclear_stats[HK_ZCLEAR_STAT_COUNT];
bool hk_zclear_stats_enabled;

/* No robust-index repairs are queued here. */
void
hk_flush_robust_index_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_g17p_mesh_skip_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_dgc_patch_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   assert(cs->dgc_patch_pending.count > 0);
   dgc_patch_flushes++;
   cs->dgc_patch_pending.count = 0;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   put(cs, OTHER);
   cs->stats.cmds++;
   if (agx_chip_is_agx2(dev->dev.chip)) {
      cs->cdm_flush_pending = true;
   } else if (agx_chip_is_agx3d(dev->dev.chip)) {
      put(cs, STRONG);
      cs->strong_flush_end = cs->current;
      cs->memory_flush_end = cs->current;
   } else {
      put(cs, WEAK);
      cs->weak_barrier_end = cs->current;
      cs->pending_dgc_prep_flush = true;
   }
}

void
hk_flush_vdm_truncate_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_pending_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_sync_note_xfer_write(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

bool
hk_defer_oq_available(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_sync_forget_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* These devices never map memory at a second address, so the real
 * function adds no flush either.
 */
void
hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

bool
hk_optimize_empty_vdm(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

void *
hk_cmd_buffer_emit_vdm_terminate(struct hk_cmd_buffer *cmd, void *current)
{
   (void)cmd;
   (void)current;
   abort();
}

uint64_t
hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data, uint32_t size,
               uint32_t alignment)
{
   (void)cmd;
   (void)data;
   (void)size;
   (void)alignment;
   abort();
}

uint64_t
hk_pool_usc_upload(struct hk_cmd_buffer *cmd, const void *data, uint32_t size,
                   uint32_t alignment)
{
   (void)cmd;
   (void)data;
   (void)size;
   (void)alignment;
   abort();
}

/* Only hk_tess_batch_open() sets an error, on allocation failure. */
VkResult
__vk_errorf(const void *obj, VkResult error, const char *file, int line,
            const char *format, ...)
{
   (void)obj;
   (void)file;
   (void)line;
   (void)format;
   abort();
   return error;
}
