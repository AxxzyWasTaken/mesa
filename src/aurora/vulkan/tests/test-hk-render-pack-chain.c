/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Barrier chains through command buffers packed into one render. Records
 * programs of barriers and work, submits them packed and unpacked through the
 * real packer and resolver, and compares what each piece of work waits for,
 * directly or through other work. Packing may add waits, never lose one, and
 * no barrier keeps renders apart that only write attachments.
 *
 *    test-hk-render-pack-chain CHIP [attachments]
 *
 * No device or GPU.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/genxml/agx_pack.h"
#include "aurora/lib/agx_vdm_stream_terminate_core.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_pass_merge.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "hk_sync.h"

static unsigned tests, failures;

#define T(name, cond)                                                          \
   do {                                                                        \
      const bool ok_ = (cond);                                                 \
      tests++;                                                                 \
      failures += !ok_;                                                        \
      printf("%s %s\n", ok_ ? "PASS" : "FAIL", name);                          \
   } while (0)

/* Fixtures are large, and each of the many programs reuses the memory of the
 * one before it. */
static char *arena;
static size_t arena_used;
#define ARENA_SIZE (64u << 20)

static void *
test_alloc(size_t size)
{
   size = ALIGN_POT(size, 64);
   if (!arena)
      arena = malloc(ARENA_SIZE);
   assert(arena && size <= ARENA_SIZE - arena_used);
   void *ptr = arena + arena_used;
   arena_used += size;
   return memset(ptr, 0, size);
}

enum stage {
   FRAGMENT,
   COLOR,
   VERTEX,
   VERTEX_FRAGMENT,
   COMPUTE,
   COPY,
   ALL,
   /* Not in the exhaustive pairs of barriers, which stop at ALL. */
   GRAPHICS,
   /* Only in cases of their own: builds are HK_SYNC_COMPUTE as well. */
   BUILD_COPY,
   NR_STAGES
};
static const struct {
   const char *name;
   VkPipelineStageFlags2 stages;
   VkAccessFlags2 writes, reads;
} scopes[] = {
#define S(stage)  VK_PIPELINE_STAGE_2_##stage##_BIT
#define A(access) VK_ACCESS_2_##access##_BIT
   [FRAGMENT] = {"FRAGMENT", S(FRAGMENT_SHADER), A(SHADER_WRITE),
                 A(SHADER_READ)},
   [COLOR] = {"COLOR", S(COLOR_ATTACHMENT_OUTPUT), A(COLOR_ATTACHMENT_WRITE),
              A(COLOR_ATTACHMENT_READ)},
   [VERTEX] = {"VERTEX", S(VERTEX_SHADER), A(SHADER_WRITE), A(SHADER_READ)},
   [VERTEX_FRAGMENT] = {"VERTEX|FRAGMENT",
                        S(VERTEX_SHADER) | S(FRAGMENT_SHADER), A(SHADER_WRITE),
                        A(SHADER_READ)},
   [COMPUTE] = {"COMPUTE", S(COMPUTE_SHADER), A(SHADER_WRITE), A(SHADER_READ)},
   [COPY] = {"COPY", S(COPY), A(TRANSFER_WRITE), A(TRANSFER_READ)},
   [ALL] = {"ALL", S(ALL_COMMANDS), A(MEMORY_WRITE), A(MEMORY_READ)},
   [GRAPHICS] = {"ALL_GRAPHICS", S(ALL_GRAPHICS), A(MEMORY_WRITE),
                 A(MEMORY_READ)},
   [BUILD_COPY] = {"BUILD|COPY",
                   VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                      S(COPY),
                   A(MEMORY_WRITE), A(MEMORY_READ)},
#undef S
#undef A
};

/* The stages of a barrier's first scope with the logically earlier ones, and of
 * its second scope with the logically later ones (Vulkan 1.3, 7.1.2). Two
 * barriers form a chain if they share a stage of the second scope of one and
 * the first scope of the other. */
enum {
   LINK_INDIRECT = 1 << 0,
   LINK_VERTEX = 1 << 1,
   LINK_FRAGMENT = 1 << 2,
   LINK_COLOR = 1 << 3,
   LINK_COMPUTE = 1 << 4,
   LINK_COPY = 1 << 5,
   LINK_BUILD = 1 << 6,
   LINK_TO_VERTEX = LINK_INDIRECT | LINK_VERTEX,
   LINK_TO_FRAGMENT = LINK_TO_VERTEX | LINK_FRAGMENT,
   LINK_GRAPHICS = LINK_TO_FRAGMENT | LINK_COLOR,
   LINK_ALL = LINK_GRAPHICS | LINK_COMPUTE | LINK_COPY | LINK_BUILD,
};
static const struct {
   uint8_t first, second;
} links[] = {
   [FRAGMENT] = {LINK_TO_FRAGMENT, LINK_FRAGMENT | LINK_COLOR},
   [COLOR] = {LINK_GRAPHICS, LINK_COLOR},
   [VERTEX] = {LINK_TO_VERTEX, LINK_GRAPHICS & ~LINK_INDIRECT},
   [VERTEX_FRAGMENT] = {LINK_TO_FRAGMENT, LINK_GRAPHICS & ~LINK_INDIRECT},
   [COMPUTE] = {LINK_INDIRECT | LINK_COMPUTE, LINK_COMPUTE},
   [COPY] = {LINK_COPY, LINK_COPY},
   [ALL] = {LINK_ALL, LINK_ALL},
   /* Draw indirect is the first stage of a dispatch as well. */
   [GRAPHICS] = {LINK_GRAPHICS, LINK_GRAPHICS | LINK_COMPUTE},
   [BUILD_COPY] = {LINK_BUILD | LINK_COPY, LINK_BUILD | LINK_COPY},
};

/* The render before the run draws to the first image, those in the run to the
 * second, and the one after it to the third. */
static struct hk_image images[3];

static void
init_images(void)
{
   static struct hk_device_memory memory;
   uint64_t addr = 0x30000000, seen = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      do {
         addr += 0x10000;
      } while (hk_sync_image_bloom(addr) & seen);
      seen |= hk_sync_image_bloom(addr);
      images[i].vk.base.type = VK_OBJECT_TYPE_IMAGE;
      images[i].vk.samples = VK_SAMPLE_COUNT_1_BIT;
      images[i].plane_count = 1;
      images[i].planes[0].mem = &memory;
      images[i].planes[0].addr = addr;
      images[i].planes[0].layout.size_B = 0x10000;
   }
}

/* All zeros is none. */
struct barrier {
   bool set;
   enum stage src, dst;
   /* An image barrier for this image, one-based, or a memory barrier. */
   uint8_t image;
   /* The image changes its layout. */
   bool transition;
   /* A buffer memory barrier instead of a global memory barrier. */
   bool buffer;
};
#define B(src, dst) {true, src, dst}

/* One render of the run, in a command buffer of its own. */
struct member {
   /* After `first`, a dispatch the packer moves in front of the run. */
   struct barrier first;
   bool dispatch;
   struct barrier head[2];
   /* The render writes memory from a shader. */
   bool writes;
   /* A pre-rasterization stage writes external memory (vtx_exec). */
   bool vtx_exec;
   /* Its vertex shaders sample the first image, and the driver knows that they
    * sample no other. */
   bool samples, known;
   /* With program::lists, the render binds the first image as an attachment
    * too, so shaders that sample no known image cannot read that one. */
   bool binds_first;
   /* The render is two render passes in one stream, with this between. */
   struct barrier inside;
   struct barrier tail[2];
   /* A command buffer of this barrier alone follows, or of a timestamp of
    * `stage` as well, after or before the barrier. */
   struct barrier bridge;
   bool stamp, stamp_first;
   enum stage stage;
};

#define MAX_MEMBERS 3
struct program {
   unsigned count;
   /* At the end of the command buffer before the run. */
   struct barrier before;
   struct member m[MAX_MEMBERS];
   /* Before the work after the run. */
   struct barrier later;
   /* The vertex shaders of the render after the run sample the second image. */
   bool later_samples, later_known;
   /* The render before the run only draws to its attachment. */
   bool before_draws;
   /* The copy before the run comes before the dispatch, not after it. */
   bool copy_first;
   /* The renders say which images they bind in attachment-only layouts, and the
    * vertex shaders whose images are not known write nothing. */
   bool lists;
   /* With `lists`, the images (a mask) that the render after the run binds
    * next to its own. */
   uint8_t later_binds;
};

/* The images that the pass of member m binds, as a mask. */
static uint8_t
member_binds(const struct member *m)
{
   return BITFIELD_BIT(1) | (m->binds_first ? BITFIELD_BIT(0) : 0);
}

/* The work of a program. That before the run is in one command buffer, and so
 * is that after it. */
enum {
   RENDER_BEFORE,
   DISPATCH_BEFORE,
   COPY_BEFORE,
   MEMBER,
   MEMBER_DISPATCH = MEMBER + MAX_MEMBERS,
   MEMBER_STAMP = MEMBER_DISPATCH + MAX_MEMBERS,
   DISPATCH_AFTER = MEMBER_STAMP + MAX_MEMBERS,
   COPY_AFTER,
   RENDER_AFTER,
   NR_WORK,
};
static const char *const work_names[NR_WORK] = {
   "render",
   "dispatch",
   "copy",
   "member 0",
   "member 1",
   "member 2",
   "member 0's dispatch",
   "member 1's dispatch",
   "member 2's dispatch",
   "member 0's timestamp",
   "member 1's timestamp",
   "member 2's timestamp",
   "later dispatch",
   "later copy",
   "later render",
};

struct result {
   /* The work each piece waits for, for the whole of it and for the vertex
    * half of a render. */
   uint16_t waits[NR_WORK][2];
   /* The members in the same render as each member, itself included. */
   uint16_t merged[MAX_MEMBERS];
   /* The renders the members ended up in. */
   unsigned renders;
};

static struct hk_cmd_buffer *
new_cmd(struct hk_device *dev)
{
   struct hk_cmd_buffer *cmd = test_alloc(sizeof(*cmd));
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd->control_streams);
   list_inithead(&cmd->vdm_allocations);
   list_inithead(&cmd->uploader.main.bos);
   util_dynarray_init(&cmd->sync_pass_records, NULL);
   return cmd;
}

/* The streams keep their address when they are packed. */
static uint64_t
stream_addr(unsigned work)
{
   return UINT64_C(0x1001000000) + work * 0x10000;
}

static void
record_compute(struct hk_cmd_buffer *cmd, unsigned work, bool copy)
{
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->addr = stream_addr(work);
   cs->stats.calls = cs->stats.cmds = 1;
   cmd->sync.kind_override = copy ? HK_SYNC_XFER : 0;
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cs, true);
   cmd->sync.kind_override = 0;
}

static void
record_stamp(struct hk_cmd_buffer *cmd, unsigned work, enum stage stage)
{
   alignas(8) static uint64_t values[MAX_MEMBERS];
   static struct agx_bo pool = {.size = sizeof(values), ._map = values};
   const uint32_t offset_B = (work - MEMBER_STAMP) * sizeof(values[0]);
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->addr = stream_addr(work);
   cs->timestamp.end = (struct agx_timestamp_req){
      .addr = UINT64_C(0x5000000) + offset_B,
      .pool_bo = &pool,
      .pool_map = values,
      .handle = 7,
      .offset_B = offset_B,
   };
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   hk_sync_src_dep(cmd,
                   hk_sync_stamp_scope(hk_sync_kinds_src(scopes[stage].stages)),
                   cs, dep);
   cmd->sync.kind_override = HK_SYNC_STAMP;
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cs, true);
   cmd->sync.kind_override = 0;
   hk_sync_dep_merge_prior(&cs->sync.dep[HK_SYNC_VDM], dep[HK_SYNC_VDM].prior,
                           dep[HK_SYNC_VDM].rpack_vdm_img_bloom);
}

static void
init_pass(struct hk_render_pack_pass *p)
{
   static uint8_t view;
   p->att[0] = (struct hk_render_pack_att){
      .iview = (const void *)&view,
      .image = &images[1].vk,
      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .samples = 1,
   };
   p->area = (VkRect2D){.extent = {256, 128}};
   p->layer_count = 1;
   p->color_count = 1;
   p->layout_proof = true;
}

static void
record_render(struct hk_cmd_buffer *cmd, unsigned work,
              const struct hk_image *target, bool writes,
              const struct hk_image *sampled, bool known, bool vtx_exec,
              uint8_t binds)
{
   const enum agx_chip chip = hk_cmd_buffer_device(cmd)->dev.chip;
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->cmd = cmd;
   cs->type = HK_CS_VDM;
   cs->addr = stream_addr(work);
   cs->stats.calls = cs->stats.cmds = 1;
   cs->g17p_pass_begins = cs->g17p_pass_ends = true;
   cs->tib.nr_samples = 1;
   cs->tib.sample_size_B = 4;
   cs->tib.tile_size = 32 * 32;
   cs->cr.width = cs->area_x1 = 256;
   cs->cr.height = cs->area_y1 = 128;
   cs->cr.layers = 1;
   cs->cr.bg.main.usc = cs->cr.bg.partial.usc = 0x1000040;
   cs->cr.eot.main.usc = cs->cr.eot.partial.usc = 0x1000080;
   cs->tile_resources.stage = 1;

   uint8_t *bytes = test_alloc(64 + HK_CS_SPACE_PADDING);
   struct agx_vdm_stream_terminate_core t;
   assert(agx_vdm_stream_terminate_core_pack(chip, &t));
   memcpy(bytes + 60, t.bytes, t.length);
   cs->start = bytes;
   cs->current = bytes + 60 + t.length;
   cs->end = bytes + 64 + HK_CS_SPACE_PADDING;
   cmd->render_pack.terminate = bytes + 60;

   hk_sync_begin_rendering(cmd, false);
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   render->att_bloom = hk_image_att_bloom_cmd(cmd, &target->vk);
   render->sync_atts_exact = binds != 0;
   render->sync_written_atts.count = render->sync_excl_atts.count = 0;
   u_foreach_bit(i, binds) {
      render->att_bloom |= hk_image_att_bloom_cmd(cmd, &images[i].vk);
      hk_sync_att_list_add(&render->sync_written_atts, &images[i], 0, 0, 1,
                           HK_SYNC_ATT_COLOR);
      hk_sync_att_list_add(&render->sync_excl_atts, &images[i], 0, 0, 1,
                           HK_SYNC_ATT_COLOR);
   }
   list_addtail(&cs->node, &cmd->control_streams);
   struct hk_cs *self = cs;
   hk_sync_stream_created(cmd, cs, &self, false);
   if (writes) {
      hk_sync_note_memory_write(cmd, cs);
      cs->m5_shader_writes_memory = true;
   }
   if (sampled) {
      cs->sync.read_img_bloom = hk_image_att_bloom(&sampled->vk);
      if (known)
         hk_sync_vertex_images_bloom(cmd, cs, cs->sync.read_img_bloom);
      else if (binds)
         hk_sync_vertex_images_readonly(cmd, cs);
      else
         hk_sync_vertex_images(cmd, cs);
   }
   if (vtx_exec)
      hk_sync_vertex_exec(cmd, cs);
   hk_sync_end_rendering(cmd, false);

   if (work >= MEMBER && work < MEMBER + MAX_MEMBERS) {
      cmd->render_pack.head = cmd->render_pack.tail = true;
      init_pass(&cmd->render_pack.head_pass);
      init_pass(&cmd->render_pack.tail_pass);
   }
}

static void
record_barrier(struct hk_cmd_buffer *cmd, const struct barrier *b)
{
   if (!b->set)
      return;
   const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = scopes[b->src].stages,
      .srcAccessMask = scopes[b->src].writes,
      .dstStageMask = scopes[b->dst].stages,
      .dstAccessMask = scopes[b->dst].reads,
   };
   const VkBufferMemoryBarrier2 buffer = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = scopes[b->src].stages,
      .srcAccessMask = scopes[b->src].writes,
      .dstStageMask = b->dst == VERTEX ? VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT
                                       : scopes[b->dst].stages,
      .dstAccessMask = b->dst == VERTEX
                          ? VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT
                          : scopes[b->dst].reads,
      .size = VK_WHOLE_SIZE,
   };
   const VkImageMemoryBarrier2 image = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = scopes[b->src].stages,
      .srcAccessMask = scopes[b->src].writes,
      .dstStageMask = scopes[b->dst].stages,
      .dstAccessMask = scopes[b->dst].reads,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = !b->transition    ? VK_IMAGE_LAYOUT_GENERAL
                   : b->dst == COLOR ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                     : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .image = hk_image_to_handle(&images[b->image ? b->image - 1 : 0]),
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = !b->image && !b->buffer,
      .pMemoryBarriers = &memory,
      .bufferMemoryBarrierCount = b->buffer != 0,
      .pBufferMemoryBarriers = &buffer,
      .imageMemoryBarrierCount = b->image != 0,
      .pImageMemoryBarriers = &image,
   };
   if (cmd->render_pack.head_open || cmd->render_pack.tail_open)
      hk_render_pack_note_barrier(cmd, &info);
   hk_sync_pipeline_barrier_info(cmd, &info, true);
   hk_render_pack_barrier_done(cmd);
}

/* The run's command buffers with those before and after it. */
static unsigned
record(struct hk_device *dev, const struct program *p,
       struct vk_command_buffer **out)
{
   struct hk_cmd_buffer *cmds[2 * MAX_MEMBERS + 2];
   unsigned n = 0;
   struct hk_cmd_buffer *before = cmds[n++] = new_cmd(dev);
   record_render(before, RENDER_BEFORE, &images[0], !p->before_draws, NULL,
                 false, false, p->lists ? BITFIELD_BIT(0) : 0);
   for (unsigned i = 0; i < 2; ++i) {
      const bool copy = p->copy_first != i;
      record_compute(before, copy ? COPY_BEFORE : DISPATCH_BEFORE, copy);
   }
   record_barrier(before, &p->before);
   for (unsigned i = 0; i < p->count; ++i) {
      const struct member *m = &p->m[i];
      struct hk_cmd_buffer *cmd = cmds[n++] = new_cmd(dev);
      struct hk_render_pack_edges *e = &cmd->render_pack;
      e->head_open = true;
      record_barrier(cmd, &m->first);
      if (m->dispatch)
         record_compute(cmd, MEMBER_DISPATCH + i, false);
      record_barrier(cmd, &m->head[0]);
      record_barrier(cmd, &m->head[1]);
      assert(e->head_open);
      e->head_open = false;
      record_render(cmd, MEMBER + i, &images[1], m->writes,
                    m->samples ? &images[0] : NULL, m->known, m->vtx_exec,
                    p->lists ? member_binds(m) : 0);
      hk_render_pack_order_instance(e, false, false);
      e->tail_open = true;
      if (m->inside.set) {
         record_barrier(cmd, &m->inside);
         hk_render_pack_order_instance(e, true, true);
      }
      record_barrier(cmd, &m->tail[0]);
      record_barrier(cmd, &m->tail[1]);
      assert(e->tail_open);
      e->tail_open = false;
      if (m->bridge.set || m->stamp) {
         cmd = cmds[n++] = new_cmd(dev);
         cmd->render_pack.head_open = true;
         if (m->stamp && m->stamp_first)
            record_stamp(cmd, MEMBER_STAMP + i, m->stage);
         record_barrier(cmd, &m->bridge);
         if (m->stamp && !m->stamp_first)
            record_stamp(cmd, MEMBER_STAMP + i, m->stage);
         assert(cmd->render_pack.head_open);
      }
   }
   struct hk_cmd_buffer *after = cmds[n++] = new_cmd(dev);
   record_barrier(after, &p->later);
   record_compute(after, DISPATCH_AFTER, false);
   record_compute(after, COPY_AFTER, true);
   record_render(after, RENDER_AFTER, &images[2], false,
                 p->later_samples ? &images[1] : NULL, p->later_known, false,
                 p->lists ? BITFIELD_BIT(2) | p->later_binds : 0);
   assert(n <= ARRAY_SIZE(cmds));

   for (unsigned i = 0; i < n; ++i) {
      hk_sync_fold_att_barrier(cmds[i]);
      hk_sync_fold_barrier_skip(cmds[i]);
      hk_sync_fold_cdm_ro_img_barriers(cmds[i]);
      out[i] = &cmds[i]->vk;
   }
   return n;
}

static struct result
run(struct hk_device *dev, const struct program *p, bool pack)
{
   arena_used = 0;
   struct vk_command_buffer *cmds[2 * MAX_MEMBERS + 2];
   const struct vk_queue_submit submit = {
      .command_buffers = cmds,
      .command_buffer_count = record(dev, p, cmds),
   };
   struct hk_queue *q = test_alloc(sizeof(*q));
   q->sync.exact_prior = true;
   q->sync.direct_single_footprints = true;
   q->sync.precise_tile_evictions = true;
   struct vk_queue_submit packed = submit;
   if (pack && !hk_render_pack_runs(dev, q, &submit, &packed))
      packed = submit;
   q->drm.timeline_value = 1;
   assert(hk_sync_resolve_submit(
      q, (struct hk_cmd_buffer *const *)packed.command_buffers,
      packed.command_buffer_count, false, false, 0, NULL));

   /* The work at each position of a subqueue and before it, with all that
    * they wait for: a wait for a position is for the earlier ones too. */
   uint16_t done[HK_SYNC_NUM_SQ][NR_WORK + 1] = {0}, seen = 0;
   unsigned count[HK_SYNC_NUM_SQ] = {0};
   struct result r = {0};
   for (unsigned i = 0; i < packed.command_buffer_count; ++i) {
      const struct hk_cmd_buffer *cmd = (void *)packed.command_buffers[i];
      list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
         const unsigned work = (cs->addr - stream_addr(0)) / 0x10000;
         const unsigned members =
            cs->type == HK_CS_VDM ? MAX2(cs->render_pack_members, 1) : 1;
         assert(work + members <= NR_WORK);
         const uint16_t works = BITFIELD_RANGE(work, members);
         const struct hk_sync_resolved *res = &cs->sync.resolved;
         uint16_t waits[2] = {0};
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            const uint64_t whole = res->barrier[sq] == DRM_ASAHI_BARRIER_NONE
                                      ? res->prior[sq]
                                      : res->barrier[sq];
            const uint64_t vertex =
               res->barrier_ta[sq] == DRM_ASAHI_BARRIER_NONE
                  ? res->prior_ta[sq]
                  : res->barrier_ta[sq];
            assert(whole <= count[sq] && vertex <= count[sq]);
            waits[0] |= done[sq][whole] | done[sq][vertex];
            waits[1] |= done[sq][vertex];
         }
         const unsigned sq = cs->type == HK_CS_VDM ? HK_SYNC_VDM : HK_SYNC_CDM;
         done[sq][count[sq] + 1] = done[sq][count[sq]] | works | waits[0];
         /* No barrier names a timestamp. Later work on the subqueue only waits
          * for one, and for what it waits for, if it is in the way. */
         if (!pack && work >= MEMBER_STAMP && work < MEMBER_STAMP + MAX_MEMBERS)
            done[sq][count[sq] + 1] = done[sq][count[sq]];
         count[sq]++;
         seen |= works;
         u_foreach_bit(w, works) {
            memcpy(r.waits[w], waits, sizeof(waits));
            if (w >= MEMBER && w < MEMBER + MAX_MEMBERS)
               r.merged[w - MEMBER] = works;
         }
         if (work >= MEMBER && work < MEMBER + MAX_MEMBERS)
            r.renders++;
      }
   }

   /* A timestamp that the packed render took over is written at its end. */
   for (unsigned i = 0; i < p->count; ++i) {
      if (p->m[i].stamp && !(seen & BITFIELD_BIT(MEMBER_STAMP + i)))
         r.waits[MEMBER_STAMP + i][0] = r.waits[MEMBER_STAMP + i][1] =
            r.waits[MEMBER + i][0] | r.merged[i];
   }

   hk_queue_rpack_free_packets(q);
   util_dynarray_fini(&q->rpack.commands);
   util_dynarray_fini(&q->rpack.runs);
   util_dynarray_fini(&q->rpack.targets);
   util_dynarray_fini(&q->rpack.slice_cs);
   util_dynarray_fini(&q->rpack.aux_cs);
   util_dynarray_fini(&q->rpack.table_rebases);
   return r;
}

/* Whether barriers order graphics work of member `b` after that of member `a`,
 * directly or through other work. The tile pass orders attachments. */
static bool
ordered(const struct program *p, unsigned a, unsigned b)
{
   struct barrier between[MAX_MEMBERS * 6];
   unsigned n = 0;
   for (unsigned i = a; i <= b; ++i) {
      const struct member *m = &p->m[i];
      if (i > a) {
         between[n++] = m->first;
         between[n++] = m->head[0];
         between[n++] = m->head[1];
      }
      if (i < b) {
         between[n++] = m->tail[0];
         between[n++] = m->tail[1];
         between[n++] = m->bridge;
      }
   }

   uint16_t after = HK_SYNC_GFX;
   for (unsigned i = 0; i < n; ++i) {
      if (!between[i].set ||
          !(hk_sync_kinds_src(scopes[between[i].src].stages) & after))
         continue;
      const uint16_t kinds = hk_sync_kinds_dst(scopes[between[i].dst].stages);
      if ((kinds & (HK_SYNC_GFX | HK_SYNC_GFX_FRAG)) && between[i].dst != COLOR)
         return true;
      after |= kinds & (HK_SYNC_COMPUTE | HK_SYNC_XFER);
   }
   return false;
}

static void
print_barrier(const char *name, const struct barrier *b)
{
   if (!b->set)
      return;
   printf(" %s%s -> %s", name, scopes[b->src].name, scopes[b->dst].name);
   if (b->image)
      printf(" (%s %u)", b->transition ? "transition" : "image", b->image);
   printf(";");
}

static void
print_program(const struct program *p)
{
   printf("  %s%s, %s;", p->lists ? "lists; " : "",
          p->before_draws ? "render" : "memory render",
          p->copy_first ? "copy, dispatch" : "dispatch, copy");
   print_barrier("", &p->before);
   for (unsigned i = 0; i < p->count; ++i) {
      const struct member *m = &p->m[i];
      printf(" |");
      print_barrier("", &m->first);
      if (m->dispatch)
         printf(" dispatch;");
      print_barrier("", &m->head[0]);
      print_barrier("", &m->head[1]);
      printf(" %s%s%s%s %u;", m->binds_first ? "binding " : "",
             m->known ? "known " : "", m->samples ? "sampling " : "",
             m->writes ? "memory render" : "render", i);
      print_barrier("(", &m->inside);
      print_barrier("", &m->tail[0]);
      print_barrier("", &m->tail[1]);
      if (m->stamp && m->stamp_first)
         printf(" | %s timestamp;", scopes[m->stage].name);
      print_barrier("| ", &m->bridge);
      if (m->stamp && !m->stamp_first)
         printf(" | %s timestamp;", scopes[m->stage].name);
   }
   printf(" |");
   print_barrier("", &p->later);
   printf("%s%s", p->later_known ? " known" : "",
          p->later_samples ? " sampling render" : "");
   if (p->later_binds)
      printf(" binding %x", p->later_binds);
   printf("\n");
}

/* Whether a chain of barriers orders `stages` (LINK_*) of render `to` after
 * work `from`. If only some images matter (a mask, 0: any), the last barrier
 * has to name one of them or all memory to make what the work wrote visible. */
static bool
follows(const struct program *p, unsigned from, unsigned to, uint8_t to_stages,
        uint8_t image_mask)
{
   struct {
      unsigned work;
      struct barrier barrier;
   } steps[1 + MAX_MEMBERS * 9 + 1];
   unsigned n = 0;
#define WORK(w)    steps[n++].work = 1 + (w)
#define BARRIER(b) steps[n++].barrier = (b)
   memset(steps, 0, sizeof(steps));
   BARRIER(p->before);
   for (unsigned i = 0; i < p->count; ++i) {
      const struct member *m = &p->m[i];
      BARRIER(m->first);
      WORK(MEMBER_DISPATCH + i);
      BARRIER(m->head[0]);
      BARRIER(m->head[1]);
      WORK(MEMBER + i);
      BARRIER(m->inside);
      BARRIER(m->tail[0]);
      BARRIER(m->tail[1]);
      BARRIER(m->bridge);
   }
   BARRIER(p->later);
#undef WORK
#undef BARRIER
   assert(n <= ARRAY_SIZE(steps));

   const uint8_t stages =
      from == COPY_BEFORE ? LINK_COPY
      : from == DISPATCH_BEFORE ||
            (from >= MEMBER_DISPATCH && from < MEMBER_DISPATCH + MAX_MEMBERS)
         ? LINK_COMPUTE
         : LINK_GRAPHICS;
   uint8_t after = from < MEMBER ? stages : 0;
   for (unsigned i = 0; i < n; ++i) {
      if (steps[i].work == 1 + to)
         return false;
      if (steps[i].work == 1 + from)
         after = stages;
      const struct barrier *b = &steps[i].barrier;
      if (!b->set || !(links[b->src].first & after))
         continue;
      after |= links[b->dst].second;
      if ((links[b->dst].second & to_stages) &&
          (!image_mask || !b->image ||
           (image_mask & BITFIELD_BIT(b->image - 1))))
         return true;
   }
   return false;
}

/* The images (a mask) that render `o` writes, if the driver knows them and the
 * render writes nothing else, or 0. */
static uint8_t
known_writes(const struct program *p, unsigned o)
{
   if (!p->lists)
      return 0;
   if (o == RENDER_BEFORE)
      return p->before_draws ? BITFIELD_BIT(0) : 0;
   if (o < MEMBER || o >= MEMBER + MAX_MEMBERS || p->m[o - MEMBER].writes)
      return 0;
   return member_binds(&p->m[o - MEMBER]);
}

/* The renders (a mask) that write nothing which the vertex shaders of render
 * `w` can read: they sample no image, only a known one that the render does not
 * write, or unknown ones while w binds all that the render writes. */
static uint16_t
excluded(const struct program *p, unsigned w)
{
   const bool member = w >= MEMBER && w < MEMBER + MAX_MEMBERS;
   if (!member && w != RENDER_AFTER)
      return 0;
   const struct member *m = member ? &p->m[w - MEMBER] : NULL;
   if (member && m->vtx_exec)
      return 0;
   const bool samples = member ? m->samples : p->later_samples;
   const bool known = member ? m->known : p->later_known;
   const uint8_t binds =
      member ? member_binds(m) : BITFIELD_BIT(2) | p->later_binds;
   uint8_t reads = 0;
   if (samples)
      reads = known ? BITFIELD_BIT(member ? 0 : 1) : (uint8_t)~binds;
   uint16_t renders = 0;
   for (unsigned o = 0; o < NR_WORK; ++o) {
      const uint8_t writes = known_writes(p, o);
      if (writes && !(writes & reads))
         renders |= BITFIELD_BIT(o);
   }
   return renders;
}

/* The waits that packing loses. `other_image` counts those it drops because
 * the barriers are for an image that the vertex shaders do not read. */
static unsigned
lost_waits(const struct program *p, const struct result *unpacked,
           const struct result *packed, unsigned *other_image)
{
   static unsigned shown;
   unsigned lost = 0;
   for (unsigned w = 0; w < NR_WORK; ++w) {
      for (unsigned half = 0; half < 2; ++half) {
         const bool member = w >= MEMBER && w < MEMBER + MAX_MEMBERS;
         const uint16_t merged = member ? packed->merged[w - MEMBER] : 0;
         uint16_t need = unpacked->waits[w][half];
         /* A vertex half only needs the renders that write memory or an image
          * it samples. The resolver can round up to another one. */
         if (half && (member || w == RENDER_AFTER)) {
            for (unsigned i = 0; i < p->count; ++i) {
               if (!p->m[i].writes && !(w == RENDER_AFTER && p->later_samples))
                  need &= ~BITFIELD_BIT(MEMBER + i);
            }
            need &= ~excluded(p, w);
         }
         /* Packing narrows an image barrier to the renders that draw to its
          * image or sample it. On its own, a render waits for the others too,
          * also because a wait for a position is for all work before it. */
         if (member || w == RENDER_AFTER) {
            u_foreach_bit(o, need & ~packed->waits[w][half]) {
               const uint8_t writes = known_writes(p, o);
               if (writes &&
                   !follows(p, o, w, half ? LINK_VERTEX : LINK_GRAPHICS,
                            writes))
                  need &= ~BITFIELD_BIT(o);
            }
         }
         /* If the driver knows the image that the vertex shaders read, it skips
          * work that barriers only order before accesses to another one. When
          * command buffers resolve on their own it merges the images of their
          * barriers, and can wait for such work after all. */
         if (half && (member ? p->m[w - MEMBER].known
                             : w == RENDER_AFTER && p->later_known)) {
            u_foreach_bit(o, need & ~packed->waits[w][half]) {
               if (!follows(p, o, w, LINK_VERTEX,
                            BITFIELD_BIT(member ? 0 : 1))) {
                  need &= ~BITFIELD_BIT(o);
                  ++*other_image;
               }
            }
         }
         /* One render orders its members only as far as nothing can tell. */
         bool writes = false;
         u_foreach_bit(o, merged)
            writes |= p->m[o - MEMBER].writes;
         u_foreach_bit(o, need & merged) {
            if (!writes || !ordered(p, o - MEMBER, w - MEMBER))
               need &= ~BITFIELD_BIT(o);
         }
         /* On its own, a vertex half that waits for another member also comes
          * after what that member waits for. Where one render need not order
          * the two, it only has to if barriers lead from there to the vertex
          * shaders. */
         if (half) {
            uint16_t through = 0;
            u_foreach_bit(o, unpacked->waits[w][half] & merged & ~need)
               through |= unpacked->waits[o][0];
            u_foreach_bit(o, need & through & ~packed->waits[w][half]) {
               if (!follows(p, o, w, LINK_VERTEX, 0))
                  need &= ~BITFIELD_BIT(o);
            }
         }
         const uint16_t missing = need & ~packed->waits[w][half];
         if (!missing)
            continue;
         lost++;
         if (shown < 10) {
            shown++;
            print_program(p);
            u_foreach_bit(o, missing)
               printf("    lost: %s%s after %s\n", work_names[w],
                      half ? "'s vertex half" : "", work_names[o]);
         }
      }
   }
   return lost;
}

struct tally {
   unsigned programs, packed, lost, other_image;
   /* One render whose vertex half overlaps the render before the run, or that
    * the vertex half of the one after it overlaps, for its attachments. */
   unsigned overlaps_before, overlapped_after;
};

static struct result
check(struct hk_device *dev, struct program *p, struct tally *t)
{
   struct result packed;
   for (unsigned i = 0; i < 2; ++i) {
      p->copy_first = i;
      const struct result unpacked = run(dev, p, false);
      packed = run(dev, p, true);
      t->programs++;
      t->packed += packed.renders == 1;
      unsigned other_image = 0;
      t->lost += lost_waits(p, &unpacked, &packed, &other_image) != 0;
      t->other_image += other_image != 0;
      if (packed.renders == 1) {
         const uint16_t before = BITFIELD_BIT(RENDER_BEFORE);
         const uint16_t run = BITFIELD_RANGE(MEMBER, p->count);
         t->overlaps_before += (excluded(p, MEMBER) & before) &&
                               (packed.waits[MEMBER][0] & before) &&
                               !(packed.waits[MEMBER][1] & before);
         t->overlapped_after += (excluded(p, RENDER_AFTER) & run) == run &&
                                (packed.waits[RENDER_AFTER][0] & run) &&
                                !(packed.waits[RENDER_AFTER][1] & run);
      }
   }
   return packed;
}

/* Barriers at the start of the first command buffer and at the end of the
 * second say nothing about how the two renders relate, though the second can
 * chain to the first. */
static void
test_shapes(struct hk_device *dev)
{
   static const struct {
      const char *name;
      struct barrier head, tail;
      unsigned later, waits;
   } shapes[] = {
      {"COMPUTE -> FRAGMENT | COLOR -> COMPUTE", B(COMPUTE, FRAGMENT),
       B(COLOR, COMPUTE), DISPATCH_AFTER, DISPATCH_BEFORE},
      {"COPY -> VERTEX|FRAGMENT | COLOR -> COMPUTE", B(COPY, VERTEX_FRAGMENT),
       B(COLOR, COMPUTE), DISPATCH_AFTER, COPY_BEFORE},
      {"COPY -> VERTEX|FRAGMENT | COLOR -> COPY", B(COPY, VERTEX_FRAGMENT),
       B(COLOR, COPY), COPY_AFTER, COPY_BEFORE},
      {"COMPUTE -> VERTEX|FRAGMENT | COLOR -> COPY",
       B(COMPUTE, VERTEX_FRAGMENT), B(COLOR, COPY), COPY_AFTER,
       DISPATCH_BEFORE},
      {"COMPUTE -> FRAGMENT | COLOR -> FRAGMENT", B(COMPUTE, FRAGMENT),
       B(COLOR, FRAGMENT), RENDER_AFTER, DISPATCH_BEFORE},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(shapes); ++i) {
      struct program p = {.count = 2};
      p.m[0].head[0] = shapes[i].head;
      p.m[1].tail[0] = shapes[i].tail;
      struct tally t = {0};
      const struct result r = check(dev, &p, &t);
      printf("%s:\n", shapes[i].name);
      T("the two renders form one", t.packed == t.programs);
      T("which keeps every wait", !t.lost);
      T("later work waits for both and for what they wait for",
        !((BITFIELD_RANGE(MEMBER, 2) | BITFIELD_BIT(shapes[i].waits)) &
          ~r.waits[shapes[i].later][0]));
   }
}

/* A full barrier before or after the first render, then one that only names
 * compute work, which chains to all work before the full one. The kinds of work
 * alone do not tell whether the first render is part of that. */
static void
test_full_barriers(struct hk_device *dev)
{
   for (unsigned after = 0; after < 2; ++after) {
      for (unsigned writes = 0; writes < 2; ++writes) {
         printf("ALL -> ALL %s a render%s | COMPUTE -> FRAGMENT:\n",
                after ? "after" : "before",
                writes ? " that writes memory" : "");
         struct program p = {.count = 2};
         p.m[0].writes = writes;
         *(after ? &p.m[0].tail[0] : &p.m[0].head[0]) =
            (struct barrier)B(ALL, ALL);
         p.m[1].head[0] = (struct barrier)B(COMPUTE, FRAGMENT);
         struct tally t = {0};
         const struct result r = check(dev, &p, &t);
         if (after && writes)
            T("the second render stays apart", !t.packed);
         else
            T("the two renders form one", t.packed == t.programs);
         T("which keeps every wait", !t.lost);
         T("the second render waits for all work before the run",
           !(BITFIELD_RANGE(RENDER_BEFORE, 3) & ~r.waits[MEMBER + 1][0]));
      }
   }
}

/* The chain starts in the command buffer before the run, at a render that
 * writes memory. No barrier of the run names a render. */
static void
test_chain_from_before(struct hk_device *dev)
{
   struct program p = {.count = 2, .before = B(FRAGMENT, COMPUTE)};
   p.m[0].tail[0] = (struct barrier)B(COMPUTE, COPY);
   p.m[1].head[0] = (struct barrier)B(COPY, ALL);
   struct tally t = {0};
   const struct result r = check(dev, &p, &t);
   T("a chain from before the run leaves the renders one",
     t.packed == t.programs);
   T("which keeps every wait", !t.lost);
   T("and waits for the start of the chain, with its vertex half too",
     r.waits[MEMBER + 1][0] & r.waits[MEMBER + 1][1] &
        BITFIELD_BIT(RENDER_BEFORE));
}

/* The vertex shaders of the second render sample the first image and no other,
 * so its vertex half only waits for work on that image. */
static void
test_known_images(struct hk_device *dev)
{
   /* The render before the run draws to it. The barrier on it names copies. */
   struct program p = {.count = 2, .before_draws = true};
   p.m[0].tail[0] = (struct barrier)B(COLOR, COPY);
   p.m[1].head[0] = (struct barrier){true, COPY, VERTEX_FRAGMENT, 1};
   p.m[1].samples = p.m[1].known = true;
   struct tally t = {0};
   struct result r = check(dev, &p, &t);
   T("a chain to an image that a vertex shader samples leaves the renders one",
     t.packed == t.programs);
   T("which keeps every wait", !t.lost);
   T("and whose vertex half waits for the render of that image",
     r.waits[MEMBER + 1][1] & BITFIELD_BIT(RENDER_BEFORE));

   /* The first member has the barrier on it, the second one on another. */
   p = (struct program){.count = 2, .before_draws = true};
   p.m[0].tail[0] = (struct barrier){true, COMPUTE, VERTEX_FRAGMENT, 1};
   p.m[1].head[0] = (struct barrier){true, COPY, VERTEX_FRAGMENT, 2};
   p.m[1].samples = p.m[1].known = true;
   t = (struct tally){0};
   r = check(dev, &p, &t);
   T("barriers on that image and on another leave the renders one",
     t.packed == t.programs);
   T("which keeps every wait", !t.lost);
   T("and whose vertex half waits for the compute work on that image",
     r.waits[MEMBER + 1][1] & BITFIELD_BIT(DISPATCH_BEFORE));
}

static void
test_bridge(struct hk_device *dev)
{
   /* The barrier between the command buffers completes a chain from the first
    * render to the second. */
   struct program p = {.count = 2};
   p.m[0].tail[0] = (struct barrier)B(FRAGMENT, COPY);
   p.m[0].bridge = (struct barrier)B(COPY, VERTEX_FRAGMENT);
   p.m[1].writes = true;
   struct tally t = {0};
   check(dev, &p, &t);
   T("a chain through a command buffer of barriers alone keeps the renders "
     "apart",
     !t.packed && !t.lost);

   /* Without the first link they form one. */
   p.m[0].tail[0].set = false;
   t = (struct tally){0};
   check(dev, &p, &t);
   T("the same barriers without a chain do not",
     t.packed == t.programs && !t.lost);

   /* Two attachment-only renders with a barrier-only command buffer between
    * them still pack into one render even when the barriers chain. */
   p = (struct program){.count = 2};
   p.m[0].tail[0] = (struct barrier)B(ALL, ALL);
   p.m[0].bridge = (struct barrier)B(FRAGMENT, FRAGMENT);
   t = (struct tally){0};
   check(dev, &p, &t);
   T("a barrier-only command buffer does not split attachment-only renders",
     t.packed == t.programs && !t.lost);

   /* A buffer-barrier bridge COPY -> VERTEX_INPUT chains an earlier
    * FRAGMENT -> COPY into a packed member whose pre-rasterization stage
    * writes external memory (vtx_exec): render_pack_fold_bridge_reqs() must
    * include HK_SYNC_GFX_FRAG in ta_carry so B's vertex half still waits for
    * the attachment-only render before the run. */
   p = (struct program){.count = 2, .before_draws = true};
   p.m[0].head[0] = (struct barrier)B(FRAGMENT, COPY);
   p.m[0].bridge = (struct barrier){
      .set = true,
      .src = COPY,
      .dst = VERTEX,
      .buffer = true,
   };
   p.m[1].writes = true;
   p.m[1].vtx_exec = true;
   t = (struct tally){0};
   const struct result r = check(dev, &p, &t);
   T("a buffer-barrier bridge preserves vtx_exec wait on an earlier render",
     t.packed == t.programs && !t.lost &&
        (r.waits[MEMBER + 1][1] & BITFIELD_BIT(RENDER_BEFORE)));
}

static void
test_three_members(struct hk_device *dev)
{
   /* Tails that chain from one member to the next, away from graphics. */
   struct program p = {.count = 3};
   p.m[0].head[0] = (struct barrier)B(COPY, VERTEX_FRAGMENT);
   p.m[0].tail[0] = (struct barrier)B(COLOR, COPY);
   p.m[1].tail[0] = (struct barrier)B(COPY, COMPUTE);
   p.m[2].tail[0] = (struct barrier)B(COLOR, COPY);
   struct tally t = {0};
   struct result r = check(dev, &p, &t);
   T("three renders with chained barriers at their ends form one",
     t.packed == t.programs);
   T("which keeps every wait", !t.lost);
   T("a later dispatch waits for the renders through the chain",
     r.waits[DISPATCH_AFTER][0] & BITFIELD_BIT(MEMBER));

   /* A chain to work before the run. The last member waits for it. */
   p = (struct program){.count = 3};
   p.m[0].tail[0] = (struct barrier)B(COMPUTE, COPY);
   p.m[1].tail[0] = (struct barrier)B(COPY, FRAGMENT);
   t = (struct tally){0};
   r = check(dev, &p, &t);
   T("a chain to earlier work leaves three renders one",
     t.packed == t.programs && !t.lost);
   T("that waits for the start of the chain",
     r.waits[MEMBER + 2][0] & BITFIELD_BIT(DISPATCH_BEFORE));

   /* The first barrier only names the image that the render before the run
    * draws to, which what chains to it waits for as well. */
   p = (struct program){.count = 3, .before_draws = true};
   p.m[0].head[0] = (struct barrier){true, COLOR, COPY, 1};
   p.m[1].tail[0] = (struct barrier)B(COPY, COMPUTE);
   t = (struct tally){0};
   r = check(dev, &p, &t);
   T("a chain that starts at an image leaves three renders one",
     t.packed == t.programs && !t.lost);
   T("and later work waits for the render of that image",
     r.waits[DISPATCH_AFTER][0] & BITFIELD_BIT(RENDER_BEFORE));

   /* The third render waits for the first through all three command buffers.
    * Its barrier names neither the first render nor transfer work, which it
    * waits for anyway because of the first barrier. So only the chain that the
    * second command buffer left can tell. */
   p = (struct program){.count = 3};
   p.m[0].writes = true;
   p.m[0].head[0] = (struct barrier)B(COPY, FRAGMENT);
   p.m[0].tail[0] = (struct barrier)B(FRAGMENT, COPY);
   p.m[1].tail[0] = (struct barrier)B(COPY, COMPUTE);
   p.m[2].head[0] = (struct barrier)B(COMPUTE, FRAGMENT);
   t = (struct tally){0};
   r = check(dev, &p, &t);
   T("a chain through the second of three members keeps the third apart",
     !t.packed && !t.lost);
   T("but not the first two",
     r.renders == 2 && r.merged[0] == BITFIELD_RANGE(MEMBER, 2));

   /* The same, but the barriers of the second reach graphics already. */
   p.m[1].tail[0] = (struct barrier)B(COPY, FRAGMENT);
   p.m[2].head[0].set = false;
   t = (struct tally){0};
   r = check(dev, &p, &t);
   T("so does a chain that ends before it", !t.packed && !t.lost);
   T("which leaves the first two one as well",
     r.renders == 2 && r.merged[0] == BITFIELD_RANGE(MEMBER, 2));
}

/* Both links of a chain between renders are in the command buffer of one of
 * them, so no other barrier names what they relate. */
static void
test_one_command_buffer(struct hk_device *dev)
{
   static const struct barrier link[] = {B(FRAGMENT, COMPUTE),
                                         B(COMPUTE, FRAGMENT)};
   for (unsigned place = 0; place < 4; ++place) {
      static const char *const names[] = {
         "at the end of the first", "at the start of the second",
         "around the second of three", "inside the second"};
      printf("a chain %s:\n", names[place]);
      for (unsigned writes = 0; writes < 2; ++writes) {
         struct program p = {.count = place == 2 ? 3 : 2};
         p.m[0].writes = writes;
         struct barrier *const at[][2] = {
            {&p.m[0].tail[0], &p.m[0].tail[1]},
            {&p.m[1].head[0], &p.m[1].head[1]},
            {&p.m[1].head[0], &p.m[1].tail[0]},
            {&p.m[1].head[0], &p.m[1].inside},
         };
         *at[place][0] = link[0];
         *at[place][1] = link[1];
         struct tally t = {0};
         check(dev, &p, &t);
         if (writes) {
            T("keeps the last render apart from a memory write",
              !t.packed && !t.lost);
         } else {
            T("makes no difference without one",
              t.packed == t.programs && !t.lost);
         }
      }
   }

   /* Nothing in the run precedes the chain. */
   struct program p = {.count = 2};
   p.m[0].writes = p.m[1].writes = true;
   p.m[0].head[0] = link[0];
   p.m[0].tail[0] = link[1];
   struct tally t = {0};
   check(dev, &p, &t);
   T("a chain around the first render of a run leaves the run one",
     t.packed == t.programs && !t.lost);
}

/* A dispatch before a member's render moves in front of the run. */
static void
test_dispatches(struct hk_device *dev)
{
   /* The chain ends at the first member's dispatch. */
   struct program p = {.count = 2};
   p.m[0].dispatch = true;
   p.m[0].head[0] = (struct barrier)B(COMPUTE, COPY);
   p.m[1].tail[0] = (struct barrier)B(COPY, COMPUTE);
   struct tally t = {0};
   struct result r = check(dev, &p, &t);
   T("a chain to a dispatch of the run leaves the renders one",
     t.packed == t.programs && !t.lost);
   T("later work waits for that dispatch",
     r.waits[DISPATCH_AFTER][0] & BITFIELD_BIT(MEMBER_DISPATCH));

   /* It ends before the run, and the last member's dispatch follows it. */
   p = (struct program){.count = 3};
   p.m[0].tail[0] = (struct barrier)B(FRAGMENT, COPY);
   p.m[1].tail[0] = (struct barrier)B(COPY, COMPUTE);
   p.m[2].dispatch = true;
   t = (struct tally){0};
   check(dev, &p, &t);
   T("a dispatch that follows a render through a chain does not move before it",
     !t.packed && !t.lost);

   p.m[0].tail[0] = (struct barrier)B(COPY, VERTEX);
   p.m[0].tail[1] = (struct barrier)B(COMPUTE, COPY);
   t = (struct tally){0};
   r = check(dev, &p, &t);
   T("one that follows earlier work through a chain does",
     t.packed == t.programs && !t.lost);
   T("and waits for it",
     r.waits[MEMBER_DISPATCH + 2][0] & BITFIELD_BIT(DISPATCH_BEFORE));

   /* Compute work, then a render in several command buffers. */
   p = (struct program){.count = 3};
   p.m[0].dispatch = true;
   p.m[0].head[0] = (struct barrier)B(COMPUTE, VERTEX_FRAGMENT);
   p.m[1].tail[0] = (struct barrier)B(COLOR, COLOR);
   t = (struct tally){0};
   check(dev, &p, &t);
   T("the renders after a dispatch wait for it as one",
     t.packed == t.programs && !t.lost);
}

/* ALL_GRAPHICS includes draw indirect, the first stage of a dispatch, so a
 * barrier to it chains to a later one from the compute shader. No kind of work
 * stands for that link (HK_SYNC_CHAIN_COMPUTE). */
static void
test_all_graphics(struct hk_device *dev)
{
   struct program p = {.count = 2};
   p.m[0].tail[0] = (struct barrier)B(COPY, GRAPHICS);
   p.m[1].tail[0] = (struct barrier)B(COMPUTE, COPY);
   struct tally t = {0};
   check(dev, &p, &t);
   T("a chain through ALL_GRAPHICS to compute leaves the renders one",
     t.packed == t.programs);
   T("which keeps every wait", !t.lost);
   /* The copy before the run is the last work in front of the later one. */
   p.copy_first = false;
   T("and a later copy waits for the copy before the run",
     run(dev, &p, true).waits[COPY_AFTER][0] & BITFIELD_BIT(COPY_BEFORE));

   /* The first link comes before the run, which has to keep that the second one
    * starts at the compute shader. */
   p = (struct program){.count = 2, .before = B(COPY, GRAPHICS)};
   p.m[0].tail[0] = (struct barrier)B(COMPUTE, COPY);
   t = (struct tally){0};
   check(dev, &p, &t);
   T("the same chain from before the run leaves them one",
     t.packed == t.programs && !t.lost);
   p.copy_first = false;
   T("and the later copy waits as well",
     run(dev, &p, true).waits[COPY_AFTER][0] & BITFIELD_BIT(COPY_BEFORE));

   /* The second member's dispatch would move in front of the first link. */
   p = (struct program){.count = 2};
   p.m[0].tail[0] = (struct barrier)B(COPY, GRAPHICS);
   p.m[1].first = (struct barrier)B(COMPUTE, COMPUTE);
   p.m[1].dispatch = true;
   t = (struct tally){0};
   check(dev, &p, &t);
   T("a dispatch behind such a chain does not move before it",
     !t.packed && !t.lost);

   /* Its barrier names copies, and as a build is compute work also what copies
    * wait for. But only the compute shader goes on to the render before the
    * run. */
   p = (struct program){.count = 2, .before = B(FRAGMENT, GRAPHICS)};
   p.m[0].tail[0] = (struct barrier)B(COMPUTE, COPY);
   p.m[1].first = (struct barrier)B(BUILD_COPY, COMPUTE);
   p.m[1].dispatch = true;
   t = (struct tally){0};
   const struct result r = check(dev, &p, &t);
   T("nor does one that names the work of a chain and not its stage",
     !t.packed && !t.lost);
   T("which waits for the start of the chain",
     r.waits[MEMBER_DISPATCH + 1][0] & BITFIELD_BIT(RENDER_BEFORE));
}

/* What the vertex half of the second render waits for through chains. */
static void
test_vertex_chains(struct hk_device *dev)
{
   /* The memory that the render before the run wrote, through compute. */
   struct program p = {.count = 2};
   p.m[0].tail[0] = (struct barrier)B(FRAGMENT, COMPUTE);
   p.m[1].head[0] = (struct barrier)B(COMPUTE, ALL);
   struct tally t = {0};
   struct result r = check(dev, &p, &t);
   T("a chain through compute to a vertex half leaves the renders one",
     t.packed == t.programs && !t.lost);
   T("and that half waits for the memory written before the run",
     r.waits[MEMBER + 1][1] & BITFIELD_BIT(RENDER_BEFORE));

   /* The first render waits for the dispatch before the run, in its vertex
    * stage or at its attachments. Only from the former does a barrier from the
    * vertex stage go on. */
   for (unsigned chain = 0; chain < 2; ++chain) {
      p = (struct program){.count = 2};
      p.m[0].head[0] = (struct barrier)B(ALL, COLOR);
      if (chain)
         p.m[0].head[0].dst = VERTEX_FRAGMENT;
      p.m[1].head[0] = (struct barrier){true, VERTEX, VERTEX_FRAGMENT, 1};
      p.m[1].samples = true;
      t = (struct tally){0};
      r = check(dev, &p, &t);
      T(chain ? "so does a chain through it"
              : "barriers without a chain in the vertex stage leave them one",
        t.packed == t.programs && !t.lost);
      T(chain ? "which holds the vertex half of the second"
              : "and do not hold the vertex half of the second",
        !(r.waits[MEMBER + 1][1] & BITFIELD_BIT(DISPATCH_BEFORE)) == !chain);
   }
}

/* The packed render takes over a timestamp between its members, which waits
 * like work of every class. */
static void
test_timestamp(struct hk_device *dev)
{
   struct program p = {.count = 2};
   p.m[0].tail[0] = (struct barrier)B(COMPUTE, COPY);
   p.m[0].stamp = true;
   p.m[0].stage = COPY;
   struct tally t = {0};
   const struct result r = check(dev, &p, &t);
   T("a timestamp between two renders leaves them one",
     t.packed == t.programs && !t.lost);
   T("and waits for what the barrier before it names",
     r.waits[MEMBER_STAMP][0] & BITFIELD_BIT(DISPATCH_BEFORE));
}

/* Every pair of barriers at two places of a run. Its renders write memory, or
 * nothing but their attachments, so that no order between them shows. */
static void
test_pairs(struct hk_device *dev, unsigned count, bool writes)
{
   for (unsigned a = 0; a < 2 * count; ++a) {
      for (unsigned b = a + 1; b < 2 * count; ++b) {
         struct tally t = {0};
         for (unsigned i = 0; i < 49 * 49; ++i) {
            struct program p = {.count = count};
            for (unsigned m = 0; m < count; ++m)
               p.m[m].writes = writes;
            const struct barrier x = B(i % 7, i / 7 % 7);
            const struct barrier y = B(i / 49 % 7, i / 343);
            *(a & 1 ? &p.m[a / 2].tail[0] : &p.m[a / 2].head[0]) = x;
            *(b & 1 ? &p.m[b / 2].tail[0] : &p.m[b / 2].head[0]) = y;
            check(dev, &p, &t);
         }
         printf("%u members%s, member %u's %s and member %u's %s: %u programs, "
                "%u in one render, %u lose a wait\n",
                count, writes ? " that write memory" : "", a / 2,
                a & 1 ? "end" : "start", b / 2, b & 1 ? "end" : "start",
                t.programs, t.packed, t.lost);
         T("packing loses no wait", !t.lost);
         if (!writes)
            T("no pair of barriers splits the run", t.packed == t.programs);
         else if (a == 0 && b == 2 * count - 1)
            T("barriers around the run keep it one", t.packed == t.programs);
      }
   }
}

/* Every pair of barriers with a barrier-only command buffer between two
 * renders that only write attachments. */
static void
test_bridge_pairs(struct hk_device *dev)
{
   static const char *const names[3] = {
      "member 0's end and the bridge",
      "the bridge and member 1's start",
      "before the run and the bridge",
   };
   for (unsigned k = 0; k < 3; ++k) {
      struct tally t = {0};
      for (unsigned i = 0; i < 49 * 49; ++i) {
         struct program p = {.count = 2};
         const struct barrier x = B(i % 7, i / 7 % 7);
         const struct barrier y = B(i / 49 % 7, i / 343);
         if (k == 0) {
            p.m[0].tail[0] = x;
            p.m[0].bridge = y;
         } else if (k == 1) {
            p.m[0].bridge = x;
            p.m[1].head[0] = y;
         } else {
            p.before = x;
            p.m[0].bridge = y;
         }
         check(dev, &p, &t);
      }
      printf("2 attachment-only members with bridge, %s: %u programs, "
             "%u in one render, %u lose a wait\n",
             names[k], t.programs, t.packed, t.lost);
      T("packing with a barrier-only command buffer loses no wait", !t.lost);
      T("no barrier-only command buffer splits attachment-only renders",
        t.packed == t.programs);
   }
}

/* The render before the run draws to an image that the run binds as an
 * attachment. Vertex shaders whose images are not known cannot read it. */
static void
test_excluded_images(struct hk_device *dev)
{
   const uint16_t before = BITFIELD_BIT(RENDER_BEFORE);

   /* An image barrier is for the renders that draw to its image. */
   for (unsigned image = 0; image < 3; ++image) {
      struct program p = {.count = 2, .before_draws = true, .lists = true};
      p.m[0].head[0] = (struct barrier){true, COLOR, VERTEX_FRAGMENT, image};
      struct tally t = {0};
      const struct result r = check(dev, &p, &t);
      T("a barrier before renders with attachment lists leaves them one",
        t.packed == t.programs && !t.lost);
      T("which waits for the render before unless the barrier is for an image "
        "that that one does not draw to",
        !(r.waits[MEMBER][0] & before) == (image == 2));
      T("and its vertex half does not wait if its shaders sample no image",
        !(r.waits[MEMBER][1] & before));
   }

   for (unsigned bound = 0; bound < 4; ++bound) {
      struct program p = {.count = 2, .before_draws = true, .lists = true};
      p.before = (struct barrier)B(COLOR, VERTEX_FRAGMENT);
      for (unsigned i = 0; i < 2; ++i) {
         p.m[i].samples = true;
         p.m[i].binds_first = bound & BITFIELD_BIT(i);
      }
      struct tally t = {0};
      const struct result r = check(dev, &p, &t);
      T("renders with attachment lists are one", t.packed == t.programs);
      T("which keeps every wait", !t.lost);
      T("and whose fragment half waits for the render before",
        r.waits[MEMBER][0] & before);
      T("its vertex half waits unless every member binds that image",
        !(r.waits[MEMBER][1] & before) == (bound == 3));
   }

   /* The render after the run, and what the members bind. */
   for (unsigned binds = 0; binds < 4; ++binds) {
      struct program p = {.count = 2, .before_draws = true, .lists = true};
      p.m[1].binds_first = true;
      p.later = (struct barrier)B(COLOR, VERTEX_FRAGMENT);
      p.later_samples = true;
      p.later_binds = binds;
      struct tally t = {0};
      const struct result r = check(dev, &p, &t);
      const uint16_t run = BITFIELD_RANGE(MEMBER, 2);
      T("a run before a render with attachment lists is one",
        t.packed == t.programs && !t.lost);
      T("the vertex half of a later render waits for it unless it binds all "
        "that the members write",
        (r.waits[RENDER_AFTER][0] & run) == run &&
           !(r.waits[RENDER_AFTER][1] & run) == (binds == 3));
   }
}

static uint32_t rng_state = 1;

static uint32_t
rnd(unsigned n)
{
   rng_state = rng_state * 1664525u + 1013904223u;
   return (rng_state >> 8) % n;
}

/* A barrier in half of the places or fewer, so that runs form. */
static struct barrier
random_barrier(unsigned sparse, bool image, unsigned nr_stages)
{
   if (rnd(2 * sparse))
      return (struct barrier){0};
   const enum stage src = rnd(nr_stages), dst = rnd(nr_stages);
   struct barrier b = B(src, dst);
   if (image && rnd(4)) {
      b.image = 1 + rnd(2);
      b.transition = !rnd(4);
   }
   return b;
}

static struct program
random_program(bool images, unsigned nr_stages)
{
   struct program p = {.count = 2 + (rnd(4) != 0)};
   const unsigned sparse = 1 + rnd(3);
   p.before = random_barrier(sparse, images, nr_stages);
   for (unsigned i = 0; i < p.count; ++i) {
      struct member *m = &p.m[i];
      m->dispatch = !rnd(4);
      if (m->dispatch)
         m->first = random_barrier(sparse, images, nr_stages);
      m->head[0] = random_barrier(sparse, images, nr_stages);
      m->head[1] = random_barrier(2 * sparse, images, nr_stages);
      m->writes = !rnd(4);
      m->samples = images && !rnd(3);
      m->known = m->samples && rnd(2);
      m->tail[0] = random_barrier(sparse, images, nr_stages);
      m->tail[1] = random_barrier(2 * sparse, images, nr_stages);
      if (i + 1 < p.count && !rnd(4)) {
         m->bridge = random_barrier(1, images, nr_stages);
         m->stamp = rnd(2);
         m->stamp_first = rnd(2);
         m->stage = rnd(nr_stages);
      }
   }
   p.later = random_barrier(1, images, nr_stages);
   p.later_samples = images && rnd(2);
   p.later_known = p.later_samples && rnd(2);
   return p;
}

static void
test_random(struct hk_device *dev, unsigned count, bool images,
            unsigned nr_stages)
{
   struct tally t[MAX_MEMBERS + 1] = {0};
   for (unsigned i = 0; i < count; ++i) {
      struct program p = random_program(images, nr_stages);
      check(dev, &p, &t[p.count]);
   }
   for (unsigned n = 2; n <= MAX_MEMBERS; ++n) {
      printf("random programs of %u members%s%s: %u, %u in one render, %u lose "
             "a wait, %u drop one for another image\n",
             n, images ? " with image barriers" : "",
             nr_stages > GRAPHICS ? " and ALL_GRAPHICS" : "", t[n].programs,
             t[n].packed, t[n].lost, t[n].other_image);
      T("packing random programs loses no wait", !t[n].lost);
      T("and forms runs of all of their renders", t[n].packed);
   }
}

static void
test_random_lists(struct hk_device *dev, unsigned count, unsigned nr_stages)
{
   struct tally t = {0};
   for (unsigned i = 0; i < count; ++i) {
      struct program p = random_program(true, nr_stages);
      p.lists = true;
      p.before_draws = rnd(4) != 0;
      for (unsigned m = 0; m < p.count; ++m) {
         p.m[m].samples |= rnd(2);
         /* Shaders that are known to sample the first image keep it from being
          * an attachment. */
         p.m[m].binds_first = !p.m[m].known && rnd(4);
      }
      p.later_binds = p.later_known ? 0 : rnd(4);
      check(dev, &p, &t);
   }
   printf("random programs with attachment lists: %u, %u in one render, %u "
          "lose a wait, %u overlap the render before, %u the one after\n",
          t.programs, t.packed, t.lost, t.overlaps_before, t.overlapped_after);
   T("packing random programs with attachment lists loses no wait", !t.lost);
   T("and lets vertex halves overlap renders that they cannot read",
     t.packed && t.overlaps_before && t.overlapped_after);
}

int
main(int argc, char **argv)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G16G,
                                         AGX_CHIP_G17P, AGX_CHIP_G17S,
                                         AGX_CHIP_G18G};
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(dev && (argc == 2 || argc == 3));
   const bool attachments = argc == 3;
   assert(!attachments || !strcmp(argv[2], "attachments"));
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      if (!strcmp(argv[1], agx_chip_name(chips[i])))
         dev->dev.chip = chips[i];
   }
   assert(dev->dev.chip);
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                              DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   dev->ts_alias_pack_enabled = true;
   dev->load_hazard_frag = true;

   init_images();
   if (attachments) {
      test_pairs(dev, 2, false);
      test_pairs(dev, 3, false);
      test_bridge_pairs(dev);
   } else {
      test_shapes(dev);
      test_full_barriers(dev);
      test_chain_from_before(dev);
      test_known_images(dev);
      test_excluded_images(dev);
      test_bridge(dev);
      test_three_members(dev);
      test_one_command_buffer(dev);
      test_dispatches(dev);
      test_all_graphics(dev);
      test_vertex_chains(dev);
      test_timestamp(dev);
      test_pairs(dev, 2, true);
      test_pairs(dev, 3, true);
      test_random(dev, 20000, false, GRAPHICS);
      test_random(dev, 20000, true, GRAPHICS);
      test_random(dev, 20000, false, GRAPHICS + 1);
      test_random(dev, 20000, true, GRAPHICS + 1);
      test_random_lists(dev, 20000, GRAPHICS);
      test_random_lists(dev, 20000, GRAPHICS + 1);
   }
   free(arena);
   free(dev);
   printf("%u tests, %u failures\n", tests, failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
