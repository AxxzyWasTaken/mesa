/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Execution dependency chains across command buffers. A barrier also waits for
 * what an earlier barrier made its source stages wait for, with or without
 * work in those stages:
 *
 *    render; FRAGMENT -> COPY  |  COPY -> COLOR_ATTACHMENT; render
 *
 * Calls the real hk_sync; no GPU or DRM calls.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_queue.h"

static unsigned tests, failures;

#define T(name, cond)                                                          \
   do {                                                                        \
      const bool ok_ = (cond);                                                 \
      tests++;                                                                 \
      failures += !ok_;                                                        \
      printf("%s %s\n", ok_ ? "PASS" : "FAIL", name);                          \
   } while (0)

void
hk_zclear_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi)
{
}

/* The depth value tracking counts here; nothing reads the counters. */
uint32_t hk_zclear_stats[HK_ZCLEAR_STAT_COUNT];
bool hk_zclear_stats_enabled;

/* No memory is mapped at a second address, so the real function adds no flush
 * either. */
void
hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
}

/* The rest records payloads, which no fixture has. */
void
hk_flush_query_resets(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   if (cs->query_reset_pending)
      abort();
}

void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_tess_batch_flush(struct hk_cmd_buffer *cmd)
{
   abort();
}

void
hk_flush_robust_index_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_flush_g17p_mesh_skip_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_flush_dgc_patch_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_flush_vdm_truncate_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_flush_pending_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why)
{
   abort();
}

bool
hk_defer_oq_available(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                       uint64_t address, uint64_t size, uint32_t value)
{
   abort();
}

struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd, struct hk_uploader *uploader,
                        uint32_t size, uint32_t alignment,
                        enum hk_cmd_bo_type type)
{
   abort();
}

struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   abort();
}

/* Fixtures are large, and each of the many programs below reuses the memory
 * of the one before it. */
static char *arena;
static size_t arena_used;
#define ARENA_SIZE (64u << 20)

static void *
test_alloc(size_t size)
{
   size = ALIGN_POT(size, 64);
   if (!arena)
      arena = malloc(ARENA_SIZE);
   if (!arena || size > ARENA_SIZE - arena_used) {
      fputs("Failed to allocate synchronization test fixture\n", stderr);
      exit(EXIT_FAILURE);
   }
   void *ptr = arena + arena_used;
   arena_used += size;
   return memset(ptr, 0, size);
}

static struct hk_device *
new_device(enum agx_chip chip)
{
   struct hk_device *dev = test_alloc(sizeof(*dev));
   dev->dev.chip = chip;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   dev->load_hazard_frag = true;
   return dev;
}

/* What the renders of a program draw to. Image barriers name the first. */
static struct hk_image images[3];

static void
init_images(void)
{
   uint64_t addr = 0x30000000, seen = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      do {
         addr += 0x10000;
      } while (hk_sync_image_bloom(addr) & seen);
      seen |= hk_sync_image_bloom(addr);
      images[i].vk.base.type = VK_OBJECT_TYPE_IMAGE;
      images[i].plane_count = 1;
      images[i].planes[0].addr = addr;
   }
}

static struct hk_queue *
new_queue(bool exact)
{
   struct hk_queue *q = test_alloc(sizeof(*q));
   q->sync.exact_prior = exact;
   q->sync.direct_single_footprints = true;
   q->sync.precise_tile_evictions = true;
   return q;
}

static struct hk_cmd_buffer *
new_cmd(struct hk_device *dev)
{
   struct hk_cmd_buffer *cmd = test_alloc(sizeof(*cmd));
   cmd->vk.base.device = &dev->vk;
   list_inithead(&cmd->control_streams);
   util_dynarray_init(&cmd->sync_pass_records, NULL);
   return cmd;
}

enum work { NOTHING, RENDER, MEMORY_RENDER, DISPATCH, COPY, NR_WORK };
static const char *const work_names[] = {"nothing", "render", "memory render",
                                         "dispatch", "copy"};

/* A render draws to `target`. All its stages sample `read`, unless NULL. */
static struct hk_cs *
record_with(struct hk_cmd_buffer *cmd, enum work work,
            const struct hk_image *target, const struct hk_image *read)
{
   if (work == NOTHING)
      return NULL;

   const bool compute = work == DISPATCH || work == COPY;
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = compute ? HK_CS_CDM : HK_CS_VDM;
   if (!compute) {
      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.att_bloom =
         hk_image_att_bloom_cmd(cmd, &target->vk);
      const uint64_t addr = target->planes[0].addr;
      hk_sync_pass_footprint_va(cmd, &target->vk, 0, 0, 1, 256, 128,
                                (VkRect2D){{0, 0}, {256, 128}}, false, false,
                                true, addr, addr + 0x10000);
      hk_sync_pass_footprints_done(cmd);
   }
   cmd->sync.kind_override = work == COPY ? HK_SYNC_XFER : 0;
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cs, compute);
   cmd->sync.kind_override = 0;
   if (work == MEMORY_RENDER)
      hk_sync_note_memory_write(cmd, cs);
   if (read && !compute) {
      cs->sync.read_img_bloom = hk_image_att_bloom(&read->vk);
      hk_sync_vertex_images(cmd, cs);
   }
   if (!compute)
      hk_sync_end_rendering(cmd, false);
   return cs;
}

enum stage { FRAGMENT, COLOR, VERTEX, COMPUTE, COPIES, ALL, NR_STAGES };
static const VkPipelineStageFlags2 stages[] = {
   [FRAGMENT] = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
   [COLOR] = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
   [VERTEX] = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
   [COMPUTE] = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   [COPIES] = VK_PIPELINE_STAGE_2_COPY_BIT,
   [ALL] = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
};
static const char *const stage_names[] = {"FRAGMENT", "COLOR",   "VERTEX",
                                          "COMPUTE",  "COPY",    "ALL"};

/* An image barrier limits the memory dependency to the image. Its execution
 * dependency, and what it chains to, are those of the memory barrier. */
enum scope { MEMORY, IMAGE, TRANSITION, NR_SCOPES };
static const char *const scope_names[] = {"", " (image)", " (transition)"};

static void
barrier(struct hk_cmd_buffer *cmd, enum scope scope, enum stage src,
        enum stage dst)
{
   if (scope == MEMORY) {
      const VkMemoryBarrier2 b = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = stages[src],
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = stages[dst],
         .dstAccessMask =
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &b,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);
      return;
   }

   /* The accesses select the paths for attachments and for images that compute
    * work wrote. */
   static const VkAccessFlags2 writes[] = {
      [FRAGMENT] = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      [COLOR] = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      [VERTEX] = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      [COMPUTE] = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      [COPIES] = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      [ALL] = VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   static const VkAccessFlags2 reads[] = {
      [FRAGMENT] = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      [COLOR] = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      [VERTEX] = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      [COMPUTE] = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      [COPIES] = VK_ACCESS_2_TRANSFER_READ_BIT,
      [ALL] = VK_ACCESS_2_MEMORY_READ_BIT,
   };
   const VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = stages[src],
      .srcAccessMask = writes[src],
      .dstStageMask = stages[dst],
      .dstAccessMask = reads[dst],
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = scope == IMAGE ? VK_IMAGE_LAYOUT_GENERAL
                   : dst == COLOR ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                  : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .image = hk_image_to_handle(&images[0]),
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b,
   };
   hk_sync_pipeline_barrier_info(cmd, &dep, true);
}

static void
finish(struct hk_cmd_buffer *cmd)
{
   hk_sync_fold_att_barrier(cmd);
   hk_sync_fold_barrier_skip(cmd);
   hk_sync_fold_cdm_ro_img_barriers(cmd);
}

static bool
submit(struct hk_queue *q, struct hk_cmd_buffer *const *cmds, unsigned count,
       uint64_t completed)
{
   q->drm.timeline_value++;
   return hk_sync_resolve_submit(q, cmds, count, false, false, completed, NULL);
}

/* What the two halves of a stream wait for, as positions on each subqueue
 * since the queue was created. Compute work has one half. */
struct waits {
   uint64_t v[2][HK_SYNC_NUM_SQ];
};

static struct waits
waits_of(const struct hk_cs *cs, const uint64_t base[HK_SYNC_NUM_SQ])
{
   const struct hk_sync_resolved *r = &cs->sync.resolved;
   struct waits w = {0};
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      w.v[0][sq] = r->barrier[sq] == DRM_ASAHI_BARRIER_NONE
                      ? r->prior[sq] : base[sq] + r->barrier[sq];
      if (cs->type == HK_CS_VDM)
         w.v[1][sq] = r->barrier_ta[sq] == DRM_ASAHI_BARRIER_NONE
                         ? r->prior_ta[sq] : base[sq] + r->barrier_ta[sq];
   }
   return w;
}

/* Where a program is cut into command buffers and submissions. */
enum split { WHOLE, ONE_SUBMISSION, TWO_SUBMISSIONS, NR_SPLITS };
static const char *const split_names[] = {"", "one submission",
                                          "two submissions"};

struct program {
   enum work first;
   enum stage src, dst;
   enum work between;
   enum stage src2, dst2;
   enum work last;
   enum scope scope, scope2;
   /* The renders read the image that the last one draws to. */
   bool overwrites;
};

/* first; src -> dst; between  |  src2 -> dst2; last */
static struct waits
run(struct hk_device *dev, bool exact, const struct program *p, enum split split)
{
   const size_t outer = arena_used;
   struct hk_queue *q = new_queue(exact);
   struct hk_cmd_buffer *a = new_cmd(dev);
   struct hk_cmd_buffer *b = split == WHOLE ? a : new_cmd(dev);
   const struct hk_image *read = p->overwrites ? &images[2] : NULL;
   record_with(a, p->first, &images[0], read);
   barrier(a, p->scope, p->src, p->dst);
   record_with(a, p->between, &images[1], read);
   if (a != b)
      finish(a);
   barrier(b, p->scope2, p->src2, p->dst2);
   struct hk_cs *last = record_with(b, p->last, &images[2], read);
   finish(b);

   uint64_t base[HK_SYNC_NUM_SQ] = {0};
   bool ok;
   if (split == TWO_SUBMISSIONS) {
      ok = submit(q, &a, 1, 0);
      memcpy(base, q->sync.submitted, sizeof(base));
      ok &= submit(q, &b, 1, 0);
   } else {
      struct hk_cmd_buffer *both[] = {a, b};
      ok = submit(q, both, split == WHOLE ? 1 : 2, 0);
   }
   if (!ok) {
      fputs("FAIL submission\n", stderr);
      exit(EXIT_FAILURE);
   }

   const struct waits w = waits_of(last, base);
   util_dynarray_fini(&a->sync_pass_records);
   if (a != b)
      util_dynarray_fini(&b->sync_pass_records);
   arena_used = outer;
   return w;
}

/* Cutting a program into command buffers loses no wait and adds none: the
 * driver records the chain of a single command buffer in the barriers.
 *
 * Behind an image barrier, a render skips earlier renders of other images
 * unless it overwrites what they read or wrote (barrier_skip_note()). The
 * driver knows that within a command buffer, so there a cut can add waits, up
 * to those of the same program with memory barriers. If every render reads
 * what the last one overwrites, that one waits as for memory barriers; its
 * vertex half, which overwrites nothing, can still skip some. A layout
 * transition can wait for any earlier render. */
static void
test_split_programs(enum agx_chip chip, bool exact, enum scope scope,
                    enum scope scope2, bool overwrites)
{
   struct hk_device *dev = new_device(chip);
   const bool transition = scope == TRANSITION || scope2 == TRANSITION;
   const bool image = scope != MEMORY || scope2 != MEMORY;
   unsigned programs = 0, lost = 0, added = 0;

   for (enum work first = RENDER; first < NR_WORK; ++first)
   for (enum work last = RENDER; last < NR_WORK; ++last)
   for (enum work between = NOTHING; between < NR_WORK; ++between)
   for (enum stage src = 0; src < NR_STAGES; ++src)
   for (enum stage dst = 0; dst < NR_STAGES; ++dst)
   for (enum stage src2 = 0; src2 < NR_STAGES; ++src2)
   for (enum stage dst2 = 0; dst2 < NR_STAGES; ++dst2) {
      /* Enough to tell a wait for the first work from one for the second. */
      if ((between == MEMORY_RENDER || between == COPY) ||
          last == MEMORY_RENDER)
         continue;
      const struct program p = {first, src,  dst,   between, src2,
                                dst2,  last, scope, scope2,  overwrites};
      struct program memory = p;
      memory.scope = memory.scope2 = MEMORY;

      struct waits least = run(dev, exact, &p, WHOLE), most = least;
      if (transition)
         memset(&most, 0xff, sizeof(most));
      else if (image)
         most = run(dev, exact, &memory, WHOLE);
      if (overwrites && !transition)
         memcpy(least.v[0], most.v[0], sizeof(least.v[0]));

      for (enum split s = ONE_SUBMISSION; s < NR_SPLITS; ++s) {
         /* A legacy queue carries nothing from one ioctl to the next. */
         if (!exact && s == TWO_SUBMISSIONS)
            continue;
         const struct waits w = run(dev, exact, &p, s);
         programs++;
         for (unsigned half = 0; half < 2; ++half) {
            for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
               const uint64_t is = w.v[half][sq];
               const bool less = is < least.v[half][sq];
               if (!less && is <= most.v[half][sq])
                  continue;
               if ((less ? lost++ : added++) < 5) {
                  printf("  %s, %s: %s; %s -> %s%s; %s | %s -> %s%s; %s: %s "
                         "half waits for %s %u, not %u\n",
                         less ? "lost" : "added", split_names[s],
                         work_names[first], stage_names[src], stage_names[dst],
                         scope_names[scope], work_names[between],
                         stage_names[src2], stage_names[dst2],
                         scope_names[scope2], work_names[last],
                         half ? "vertex" : "whole", sq ? "compute" : "render",
                         (unsigned)is,
                         (unsigned)(less ? least : most).v[half][sq]);
               }
            }
         }
      }
   }

   printf("%s, %s queue, barriers%s |%s%s: %u split programs, %u waits lost, "
          "%u added\n",
          agx_chip_name(chip), exact ? "exact" : "legacy", scope_names[scope],
          scope_names[scope2], overwrites ? ", overwriting" : "", programs,
          lost, added);
   T("a chain between command buffers loses no wait", lost == 0);
   T("a chain between command buffers adds no wait", added == 0);
}

/* Work of a program whose last render draws to image 2, which the renders
 * before it read. */
static struct hk_cs *
record(struct hk_cmd_buffer *cmd, enum work work, unsigned image)
{
   return record_with(cmd, work, &images[image], &images[2]);
}

/* The position on the render subqueue a render waits for. */
static uint64_t
render_waits(struct hk_queue *q, const struct hk_cs *cs, bool vertex)
{
   const uint64_t base[HK_SYNC_NUM_SQ] = {
      q->sync.submitted[HK_SYNC_VDM] - 1, q->sync.submitted[HK_SYNC_CDM],
   };
   return waits_of(cs, base).v[vertex][HK_SYNC_VDM];
}

static void
submit_one(struct hk_queue *q, struct hk_cmd_buffer *cmd, uint64_t completed)
{
   finish(cmd);
   if (!submit(q, &cmd, 1, completed)) {
      fputs("FAIL submission\n", stderr);
      exit(EXIT_FAILURE);
   }
}

static void
test_long_chains(enum scope scope)
{
   struct hk_device *dev = new_device(AGX_CHIP_G17C);

   /* Through command buffers of barriers alone, one submission each. */
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *cmd = new_cmd(dev);
   record(cmd, RENDER, 0);
   barrier(cmd, scope, FRAGMENT, COPIES);
   submit_one(q, cmd, 0);
   cmd = new_cmd(dev);
   barrier(cmd, scope, COPIES, COMPUTE);
   submit_one(q, cmd, 0);
   cmd = new_cmd(dev);
   struct hk_cs *cs = record(cmd, RENDER, 1);
   submit_one(q, cmd, 0);
   T("a chain that has not reached graphics holds no render",
     render_waits(q, cs, false) == 0);
   cmd = new_cmd(dev);
   barrier(cmd, scope, COMPUTE, COLOR);
   cs = record(cmd, RENDER, 2);
   submit_one(q, cmd, 0);
   T("a chain of three command buffers reaches its render and not the next",
     render_waits(q, cs, false) == 1);

   /* In one submission. */
   q = new_queue(true);
   struct hk_cmd_buffer *cmds[3] = {new_cmd(dev), new_cmd(dev), new_cmd(dev)};
   record(cmds[0], RENDER, 0);
   barrier(cmds[0], scope, FRAGMENT, COPIES);
   barrier(cmds[1], scope, COPIES, COMPUTE);
   record(cmds[1], RENDER, 1);
   barrier(cmds[2], scope, COMPUTE, COLOR);
   cs = record(cmds[2], RENDER, 2);
   for (unsigned i = 0; i < 3; ++i)
      finish(cmds[i]);
   const uint64_t none[HK_SYNC_NUM_SQ] = {0};
   T("three command buffers of one submission resolve", submit(q, cmds, 3, 0));
   T("a chain within one submission reaches its render and not the next",
     waits_of(cs, none).v[0][HK_SYNC_VDM] == 1);

   /* Barriers in the other order are no chain, wherever the split is. */
   q = new_queue(true);
   cmd = new_cmd(dev);
   record(cmd, RENDER, 0);
   barrier(cmd, scope, COPIES, COLOR);
   barrier(cmd, scope, FRAGMENT, COPIES);
   submit_one(q, cmd, 0);
   cmd = new_cmd(dev);
   cs = record(cmd, RENDER, 2);
   submit_one(q, cmd, 0);
   T("a barrier does not chain to a later one", render_waits(q, cs, false) == 0);

   /* Nothing is left to wait for once the render has completed. */
   q = new_queue(true);
   cmd = new_cmd(dev);
   record(cmd, RENDER, 0);
   barrier(cmd, scope, FRAGMENT, COPIES);
   submit_one(q, cmd, 0);
   cmd = new_cmd(dev);
   barrier(cmd, scope, COPIES, COLOR);
   cs = record(cmd, RENDER, 2);
   submit_one(q, cmd, q->drm.timeline_value);
   T("a chain ends with the completion of its render",
     render_waits(q, cs, false) == 0);
}

/* If the vertex stage reads images, its half waits for all renders of a chain.
 * Otherwise it waits for those that wrote memory, and behind image barriers,
 * which do not make that memory visible, for none. */
static void
test_vertex_half(enum scope scope)
{
   struct hk_device *dev = new_device(AGX_CHIP_G17C);

   for (unsigned reads = 0; reads < 2; ++reads) {
      const struct hk_image *read = reads ? &images[2] : NULL;
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = new_cmd(dev);
      record(cmd, MEMORY_RENDER, 0);
      record(cmd, RENDER, 1);
      barrier(cmd, scope, FRAGMENT, COPIES);
      submit_one(q, cmd, 0);
      cmd = new_cmd(dev);
      barrier(cmd, scope, COPIES, ALL);
      struct hk_cs *cs = record_with(cmd, RENDER, &images[2], read);
      submit_one(q, cmd, 0);
      T("the whole render waits for the chain",
        render_waits(q, cs, false) == 2);
      T(reads             ? "so does a vertex half that reads images"
        : scope == MEMORY ? "its vertex half waits for the memory writer in it"
                          : "its vertex half waits for nothing",
        render_waits(q, cs, true) == (reads ? 2 : scope == MEMORY));

      /* The barrier many applications end and begin a command buffer with. */
      q = new_queue(true);
      cmd = new_cmd(dev);
      record(cmd, RENDER, 0);
      barrier(cmd, scope, ALL, ALL);
      submit_one(q, cmd, 0);
      cmd = new_cmd(dev);
      barrier(cmd, scope, ALL, ALL);
      cs = record_with(cmd, RENDER, &images[2], read);
      submit_one(q, cmd, 0);
      T("a full barrier on both sides orders the render",
        render_waits(q, cs, false) == 1);
      T(reads ? "with a vertex half that reads images"
              : "and leaves its vertex half free",
        render_waits(q, cs, true) == reads);
   }
}

/* Command buffers merged into one command resolve as one. The second must not
 * be merged if its render waits for the first through a chain of barriers, or
 * if it has barriers alone and those would lose a wait. */
static void
test_merging(enum scope scope)
{
   struct hk_device *dev = new_device(AGX_CHIP_G17C);
   static const struct {
      const char *name;
      enum work first;
      enum stage src, dst, src2, dst2;
      /* The kinds of merged work that the merged command does not order. */
      uint16_t inside;
      bool chains;
   } cases[] = {
      {"a render through a copy", RENDER, FRAGMENT, COPIES, COPIES, COLOR,
       HK_SYNC_GFX, true},
      {"a dispatch through a copy", DISPATCH, COMPUTE, COPIES, COPIES, COLOR,
       HK_SYNC_GFX, true},
      {"a memory writer through a copy, to vertex work", MEMORY_RENDER,
       FRAGMENT, COPIES, COPIES, VERTEX, HK_SYNC_GFX, true},
      {"unrelated barriers", RENDER, FRAGMENT, COPIES, COMPUTE, COLOR,
       HK_SYNC_GFX, false},
      {"barriers that name the work themselves", DISPATCH, COMPUTE, COMPUTE,
       COMPUTE, COMPUTE, 0, false},
      {"full barriers", RENDER, ALL, ALL, ALL, ALL, HK_SYNC_GFX, false},
      {"a dispatch the second render waits for without the chain", DISPATCH,
       COMPUTE, FRAGMENT, FRAGMENT, FRAGMENT, HK_SYNC_GFX, false},
      {"the same with that dispatch merged", DISPATCH, COMPUTE, FRAGMENT,
       FRAGMENT, FRAGMENT, HK_SYNC_GFX | HK_SYNC_COMPUTE, true},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct hk_cmd_buffer *a = new_cmd(dev), *b = new_cmd(dev);
      record(a, cases[i].first, 0);
      barrier(a, scope, cases[i].src, cases[i].dst);
      finish(a);
      barrier(b, scope, cases[i].src2, cases[i].dst2);
      struct hk_cs *render = record(b, RENDER, 2);
      finish(b);
      const unsigned sqs = BITFIELD_MASK(HK_SYNC_NUM_SQ);
      const uint16_t inside[] = {cases[i].inside, cases[i].inside};
      struct hk_sync_tails tails = {0};
      T("nothing chains to barriers before the first member",
        !hk_sync_stream_chains(&tails, inside, render, sqs) &&
           !hk_sync_tails_chain(&tails, inside, b));
      hk_sync_note_tails(&tails, a);
      T(cases[i].name,
        (hk_sync_stream_chains(&tails, inside, render, sqs) ||
         hk_sync_tails_chain(&tails, inside, b)) == cases[i].chains);
   }

   /* The barriers of the second of three members chain to the first render. The
    * third member only names, or belongs to, what they make wait. */
   static const struct {
      const char *name;
      enum stage dst2, src3, dst3;
      bool barrier3;
   } three[] = {
      {"a render that a third member's barrier chains to", COMPUTE, COMPUTE,
       COLOR, true},
      {"a render that the second member's barrier chains to", COLOR, 0, 0,
       false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(three); ++i) {
      struct hk_cmd_buffer *cmds[3];
      struct hk_cs *render = NULL;
      for (unsigned m = 0; m < 3; ++m) {
         cmds[m] = new_cmd(dev);
         /* The third member waits for copies whether or not it chains to the
          * first render. */
         if (m == 0 && three[i].barrier3)
            barrier(cmds[m], scope, COPIES, three[i].dst3);
         if (m == 2 && three[i].barrier3)
            barrier(cmds[m], scope, three[i].src3, three[i].dst3);
         render = record(cmds[m], RENDER, m);
         if (m == 0)
            barrier(cmds[m], scope, FRAGMENT, COPIES);
         else if (m == 1)
            barrier(cmds[m], scope, COPIES, three[i].dst2);
         finish(cmds[m]);
      }
      const uint16_t inside[] = {HK_SYNC_GFX, 0};
      struct hk_sync_tails tails = {0};
      hk_sync_note_tails(&tails, cmds[0]);
      hk_sync_note_tails(&tails, cmds[1]);
      T(three[i].name, hk_sync_stream_chains(&tails, inside, render,
                                             BITFIELD_BIT(HK_SYNC_VDM)));
      if (three[i].barrier3) {
         struct hk_cmd_buffer *barriers = new_cmd(dev);
         barrier(barriers, scope, three[i].src3, three[i].dst3);
         finish(barriers);
         T("and that barriers alone chain to",
           hk_sync_tails_chain(&tails, inside, barriers));
      }
   }

   /* Builds are compute work, so a barrier from them and copies names all the
    * work that COMPUTE -> COPY made copies wait for. But only the compute shader
    * goes on to what ALL_GRAPHICS waits for since before the first member. */
   for (unsigned shader = 0; shader < 2 && scope == MEMORY; ++shader) {
      struct hk_cmd_buffer *a = new_cmd(dev), *b = new_cmd(dev);
      barrier(a, scope, COMPUTE, COPIES);
      finish(a);
      const VkMemoryBarrier2 from_copies = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask =
            VK_PIPELINE_STAGE_2_COPY_BIT |
            (shader ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                    : VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR),
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
      };
      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &from_copies,
      };
      hk_sync_pipeline_barrier_info(b, &info, true);
      struct hk_cs *dispatch = record(b, DISPATCH, 0);
      finish(b);
      const uint16_t inside[] = {HK_SYNC_GFX, 0};
      struct hk_sync_tails tails = {0};
      hk_sync_note_tails(&tails, a);
      T(shader ? "a dispatch that names the stage of a chain can move before it"
               : "one that names its work and not its stage cannot",
        hk_sync_stream_chains(&tails, inside, dispatch,
                              BITFIELD_MASK(HK_SYNC_NUM_SQ)) == !shader);
   }
}

static void
test_dropped_midpass_pre_gfx(void)
{
   struct hk_device *dev = new_device(AGX_CHIP_G17P);
   struct hk_cmd_buffer *cmd = new_cmd(dev);
   const uint64_t read_bloom = hk_image_att_bloom(&images[2].vk);

   /* 1. Prior non-empty vdm0 + dropped empty vdm1 with open pre_gfx -> vdm2
    *    must wait on BOTH vdm0 (VDM) and pre_gfx (CDM) in both halves, and
    *    keep vdm0's read_img_bloom without clobbering pass_tile_first/last. */
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = hk_image_att_bloom_cmd(cmd, &images[0].vk);
   const uint64_t addr0 = images[0].planes[0].addr;
   hk_sync_pass_footprint_va(cmd, &images[0].vk, 0, 0, 1, 256, 128,
                             (VkRect2D){{0, 0}, {256, 128}}, false, false, true,
                             addr0, addr0 + 0x10000);
   hk_sync_pass_footprints_done(cmd);

   struct hk_cs *vdm0 = test_alloc(sizeof(*vdm0));
   vdm0->type = HK_CS_VDM;
   list_addtail(&vdm0->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, vdm0, &cmd->current_cs.gfx, false);
   vdm0->sync.read_img_bloom = read_bloom;

   struct hk_cs *vdm1 = test_alloc(sizeof(*vdm1));
   vdm1->type = HK_CS_VDM;
   list_addtail(&vdm1->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, vdm1, &cmd->current_cs.gfx, false);

   struct hk_cs *pre_gfx = test_alloc(sizeof(*pre_gfx));
   pre_gfx->type = HK_CS_CDM;
   list_addtail(&pre_gfx->node, &vdm1->node);
   cmd->current_cs.pre_gfx = pre_gfx;
   hk_sync_stream_created(cmd, pre_gfx, &cmd->current_cs.pre_gfx, true);
   hk_sync_forget_stream(cmd, vdm1);
   hk_sync_note_pass_pre_gfx_wait(cmd, pre_gfx);
   list_del(&vdm1->node);
   cmd->current_cs.pre_gfx = NULL;

   T("pass_tile_first stays vdm0 after dropping empty vdm1",
     cmd->sync.pass_tile_first == vdm0);
   T("pass_tile_last stays vdm0 after dropping empty vdm1",
     cmd->sync.pass_tile_last == vdm0);

   struct hk_cs *vdm2 = test_alloc(sizeof(*vdm2));
   vdm2->type = HK_CS_VDM;
   list_addtail(&vdm2->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, vdm2, &cmd->current_cs.gfx, false);

   T("vdm2 waits on dropped pre_gfx in TA",
     vdm2->sync.dep_ta[HK_SYNC_CDM].cut == pre_gfx);
   T("vdm2 waits on dropped pre_gfx in fragment",
     vdm2->sync.dep[HK_SYNC_CDM].cut == pre_gfx);
   T("vdm2 still waits on prior vdm0 in TA",
     vdm2->sync.dep_ta[HK_SYNC_VDM].cut == vdm0);
   T("vdm2 still waits on prior vdm0 in fragment",
     vdm2->sync.dep[HK_SYNC_VDM].cut == vdm0);
   T("vdm2 preserves prior vdm0 read_img_bloom",
     (vdm2->sync.read_img_bloom & read_bloom) == read_bloom);

   hk_sync_end_rendering(cmd, false);
   T("pass_pre_gfx_wait cleared on end_rendering",
     cmd->sync.pass_pre_gfx_wait == NULL);

   /* 2. Dropping the only VDM with pre_gfx and ending the pass must not record
    *    pre_gfx as a tile attachment producer in sync_pass_records. */
   const unsigned records_before =
      util_dynarray_num_elements(&cmd->sync_pass_records,
                                 struct hk_sync_pass_record);
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = hk_image_att_bloom_cmd(cmd, &images[1].vk);
   const uint64_t addr1 = images[1].planes[0].addr;
   hk_sync_pass_footprint_va(cmd, &images[1].vk, 0, 0, 1, 256, 128,
                             (VkRect2D){{0, 0}, {256, 128}}, false, false, true,
                             addr1, addr1 + 0x10000);
   hk_sync_pass_footprints_done(cmd);

   struct hk_cs *empty_vdm = test_alloc(sizeof(*empty_vdm));
   empty_vdm->type = HK_CS_VDM;
   list_addtail(&empty_vdm->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, empty_vdm, &cmd->current_cs.gfx, false);

   struct hk_cs *pre2 = test_alloc(sizeof(*pre2));
   pre2->type = HK_CS_CDM;
   list_addtail(&pre2->node, &empty_vdm->node);
   cmd->current_cs.pre_gfx = pre2;
   hk_sync_stream_created(cmd, pre2, &cmd->current_cs.pre_gfx, true);

   hk_sync_forget_stream(cmd, empty_vdm);
   hk_sync_note_pass_pre_gfx_wait(cmd, pre2);
   list_del(&empty_vdm->node);
   cmd->current_cs.pre_gfx = NULL;
   hk_sync_end_rendering(cmd, false);

   const unsigned records_after =
      util_dynarray_num_elements(&cmd->sync_pass_records,
                                 struct hk_sync_pass_record);
   T("dropped empty pass with pre_gfx adds no attachment tile record",
     records_after == records_before);

   /* 3. Forgetting pre_gfx itself clears pass_pre_gfx_wait cleanly. */
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *pre3 = test_alloc(sizeof(*pre3));
   pre3->type = HK_CS_CDM;
   list_addtail(&pre3->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, pre3, &cmd->current_cs.pre_gfx, true);
   hk_sync_note_pass_pre_gfx_wait(cmd, pre3);
   T("pass_pre_gfx_wait records pre3", cmd->sync.pass_pre_gfx_wait == pre3);
   hk_sync_forget_stream(cmd, pre3);
   list_del(&pre3->node);
   T("forgetting pre3 updates pass_pre_gfx_wait away from pre3",
     cmd->sync.pass_pre_gfx_wait != pre3);
   hk_sync_end_rendering(cmd, false);
}

/* Submission takes a copy render out of the queue's history when the render
 * before it does the copy (hk_sync_strip_fused_copy_vdms()). That must not hide
 * the renders before the two:
 *
 *    memory render; render; copy render; FRAGMENT -> COPY
 *    memory render
 *    COPY -> ALL; render
 */
static void
test_fused_copy_in_chain(void)
{
   struct hk_device *dev = new_device(AGX_CHIP_G17C);

   for (unsigned fused = 0; fused < 2; ++fused) {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = new_cmd(dev);
      record_with(cmd, MEMORY_RENDER, &images[0], NULL);
      record_with(cmd, RENDER, &images[1], NULL);
      if (fused)
         record_with(cmd, RENDER, &images[2], NULL);
      barrier(cmd, MEMORY, FRAGMENT, COPIES);
      finish(cmd);

      struct hk_sync_resolved resolved[3] = {0};
      q->drm.timeline_value++;
      bool ok = hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, resolved);
      if (fused) {
         const uint64_t base[HK_SYNC_NUM_SQ] = {0};
         const bool strip[3] = {false, false, true};
         uint32_t renders = 3, map[4];
         ok &= hk_sync_strip_fused_copy_vdms(&q->sync, &cmd, 1, base, &renders,
                                             resolved, 3, strip, map) == 1;
      }
      T("two renders are left", ok && q->sync.submitted[HK_SYNC_VDM] == 2);

      cmd = new_cmd(dev);
      record_with(cmd, MEMORY_RENDER, &images[0], NULL);
      submit_one(q, cmd, 0);

      cmd = new_cmd(dev);
      barrier(cmd, MEMORY, COPIES, ALL);
      struct hk_cs *cs = record_with(cmd, RENDER, &images[2], NULL);
      submit_one(q, cmd, 0);
      T(fused ? "a vertex half waits for the memory writer before a fused copy"
              : "a vertex half waits for the memory writer in its chain",
        render_waits(q, cs, true) == 1);
   }
}

int
main(void)
{
   init_images();
   test_dropped_midpass_pre_gfx();
   test_fused_copy_in_chain();
   test_split_programs(AGX_CHIP_G17C, true, MEMORY, MEMORY, false);
   test_split_programs(AGX_CHIP_G17P, true, MEMORY, MEMORY, false);
   test_split_programs(AGX_CHIP_G17C, false, MEMORY, MEMORY, false);
   test_split_programs(AGX_CHIP_G17C, true, IMAGE, IMAGE, false);
   test_split_programs(AGX_CHIP_G17C, true, IMAGE, IMAGE, true);
   test_split_programs(AGX_CHIP_G17C, false, IMAGE, IMAGE, true);
   test_split_programs(AGX_CHIP_G17C, true, MEMORY, IMAGE, true);
   test_split_programs(AGX_CHIP_G17C, true, IMAGE, MEMORY, true);
   test_split_programs(AGX_CHIP_G17C, true, TRANSITION, TRANSITION, false);
   for (enum scope scope = 0; scope < NR_SCOPES; ++scope) {
      printf("Barriers%s:\n", scope_names[scope]);
      test_long_chains(scope);
      test_vertex_half(scope);
      test_merging(scope);
   }
   free(arena);
   printf("%u tests, %u failures\n", tests, failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
