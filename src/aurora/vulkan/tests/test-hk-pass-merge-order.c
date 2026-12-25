/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Barriers between two render pass instances of one command buffer, and
 * whether the second may then continue in the first one's render stream. No
 * device or GPU. */
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_render_pack.h"

#include <stdio.h>
#include <stdlib.h>

static unsigned checks, failures;

#define CHECK(cond, ...)                                                       \
   do {                                                                        \
      checks++;                                                                \
      if (!(cond)) {                                                           \
         failures++;                                                           \
         fprintf(stderr, "FAIL line %u: %s: ", __LINE__, #cond);               \
         fprintf(stderr, __VA_ARGS__);                                         \
         fprintf(stderr, "\n");                                                \
      }                                                                        \
   } while (0)

#define VS     VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
#define VI     VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT
#define IND    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
#define FS     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
#define COLOR  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
#define GFX    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT
#define CS     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
#define RT     VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
#define BUILD  VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
#define COPY   VK_PIPELINE_STAGE_2_COPY_BIT
#define XFER   VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
#define HOST   VK_PIPELINE_STAGE_2_HOST_BIT
#define ALL    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
#define TOP    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
#define BOTTOM VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT

enum barrier_type {
   MEMORY,
   BUFFER,
   IMAGE,
   BARRIER_TYPES,
};
static const char *const type_names[] = {"memory", "buffer", "image"};

struct barrier {
   VkPipelineStageFlags2 src, dst;
   /* In the same vkCmdPipelineBarrier2() as the barrier before it. */
   bool joined;
};

struct sequence {
   const char *name;
   struct barrier barriers[4];
   /* The second instance comes after the first one's shaders. */
   bool ordered;
   /* As m->non_local_src: graphics work comes after shaders of the first
    * instance, if only for attachment operations. */
   bool non_local_src;
};

static const struct sequence chains[] = {
   {"FS>CS CS>FS", {{FS, CS}, {CS, FS}}, true, true},
   {"FS>CS CS>VS", {{FS, CS}, {CS, VS}}, true, true},
   {"VS>CS CS>FS", {{VS, CS}, {CS, FS}}, true, true},
   {"GFX>CS CS>GFX", {{GFX, CS}, {CS, GFX}}, true, true},
   {"COLOR>CS CS>FS", {{COLOR, CS}, {CS, FS}}, true, false},
   {"FS>COPY COPY>VS", {{FS, COPY}, {COPY, VS}}, true, true},
   {"FS>COPY XFER>IND", {{FS, COPY}, {XFER, IND}}, true, true},
   {"FS>XFER COPY>VI", {{FS, XFER}, {COPY, VI}}, true, true},
   {"FS>CS CS>COPY COPY>FS", {{FS, CS}, {CS, COPY}, {COPY, FS}}, true, true},
   {"FS>CS CS>XFER XFER>VS", {{FS, CS}, {CS, XFER}, {XFER, VS}}, true, true},
   {"FS>CS CS>BUILD BUILD>RT RT>FS",
    {{FS, CS}, {CS, BUILD}, {BUILD, RT}, {RT, FS}}, true, true},
   {"FS>CS COPY>CS CS>FS", {{FS, CS}, {COPY, CS}, {CS, FS}}, true, true},
   {"FS>CS|COPY COPY>FS", {{FS, CS | COPY}, {COPY, FS}}, true, true},
   {"FS>HOST|CS CS>FS", {{FS, HOST | CS}, {CS, FS}}, true, true},
   /* A barrier starts a chain in one command and ends it in the next, which
    * also has another barrier. */
   {"{FS>CS COPY>COPY} {COPY>CS CS>FS}",
    {{FS, CS}, {COPY, COPY, true}, {COPY, CS}, {CS, FS, true}}, true, true},
   /* One barrier is enough. */
   {"FS>FS", {{FS, FS}}, true, true},
   {"FS>ALL", {{FS, ALL}}, true, true},
   {"ALL>ALL", {{ALL, ALL}}, true, true},
};

static const struct sequence no_chains[] = {
   {"FS>CS", {{FS, CS}}},
   {"CS>FS", {{CS, FS}}},
   {"CS>CS", {{CS, CS}}},
   {"CS>CS COPY>COPY", {{CS, CS}, {COPY, COPY}}},
   {"FS>CS COPY>FS", {{FS, CS}, {COPY, FS}}},
   {"VS>CS COPY>FS", {{VS, CS}, {COPY, FS}}},
   {"FS>COPY CS>VS", {{FS, COPY}, {CS, VS}}},
   {"FS>CS CS>CS COPY>VS", {{FS, CS}, {CS, CS}, {COPY, VS}}},
   {"CS>FS FS>CS", {{CS, FS}, {FS, CS}}},
   {"COPY>FS CS>COPY FS>CS", {{COPY, FS}, {CS, COPY}, {FS, CS}}},
   {"FS>BOTTOM TOP>FS", {{FS, BOTTOM}, {TOP, FS}}},
   /* hk_sync orders no GPU work after HOST: a stream of its own would not make
    * the second instance wait. */
   {"FS>HOST HOST>FS", {{FS, HOST}, {HOST, FS}}},
   {"FS>HOST HOST>CS CS>FS", {{FS, HOST}, {HOST, CS}, {CS, FS}}},
   /* The barriers of one command do not chain, in any order. */
   {"{FS>CS CS>FS}", {{FS, CS}, {CS, FS, true}}},
   {"{CS>FS FS>CS}", {{CS, FS}, {FS, CS, true}}},
   {"FS>CS {CS>COPY COPY>FS}", {{FS, CS}, {CS, COPY}, {COPY, FS, true}}},
};

/* Attachment operations after the first instance: one tile pass orders them,
 * but a resolve at its end must not overtake a shader. */
static const struct sequence attachment_only[] = {
   {"FS>CS CS>COLOR", {{FS, CS}, {CS, COLOR}}, false, true},
   {"FS>COPY COPY>CS CS>COLOR",
    {{FS, COPY}, {COPY, CS}, {CS, COLOR}},
    false,
    true},
   {"COLOR>CS CS>COLOR", {{COLOR, CS}, {CS, COLOR}}, false, false},
   {"FS>CS COPY>COLOR", {{FS, CS}, {COPY, COLOR}}, false, false},
   {"COLOR>COLOR", {{COLOR, COLOR}}, false, false},
};

struct fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_device_memory mem;
   struct hk_image target, other;
   struct hk_image_view view;
   VkRenderingAttachmentInfo att;
   VkRenderingInfo info;
   struct hk_cs *cs;
   uint8_t main[64 * 1024], streams[256 * 1024];
};

static void
image_init(struct fixture *f, struct hk_image *image, uint64_t addr)
{
   image->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   image->vk.image_type = VK_IMAGE_TYPE_2D;
   image->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   image->vk.extent = (VkExtent3D){128, 128, 1};
   image->vk.array_layers = image->vk.mip_levels = 1;
   image->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   image->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   image->vk.usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   image->plane_count = 1;
   image->planes[0].mem = &f->mem;
   image->planes[0].addr = addr;
   image->planes[0].layout = (struct ail_layout){
      .width_px = 128,
      .height_px = 128,
      .depth_px = 1,
      .levels = 1,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .sample_count_sa = 1,
      .renderable = true,
   };
   ail_make_miptree(&image->planes[0].layout);
}

/* One instance has ended in f->cs. */
static struct fixture *
fixture_create(enum agx_chip chip, VkImageLayout layout, bool writes_memory)
{
   struct fixture *f = calloc(1, sizeof(*f));
   if (!f)
      abort();
   f->pdev.queue_family_count = 1;
   f->pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.dev.chip = chip;
   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   list_inithead(&f->pool.free_cs);

   struct hk_cmd_buffer *cmd = &f->cmd;
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &f->dev.vk;
   cmd->vk.pool = &f->pool.vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd->control_streams);
   cmd->uploader.main.map = f->main;
   cmd->uploader.main.capacity = sizeof(f->main);
   cmd->uploader.streams.map = f->streams;
   cmd->uploader.streams.capacity = sizeof(f->streams);
   cmd->render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd->render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd->render_pack);

   image_init(f, &f->target, 0x10000000);
   image_init(f, &f->other, 0x20000000);
   f->view.vk = (struct vk_image_view){
      .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
      .image = &f->target.vk,
      .view_type = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .level_count = 1,
      .layer_count = 1,
   };
   f->att = (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&f->view),
      .imageLayout = layout,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   f->info = (VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {128, 128}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &f->att,
   };

   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *cs = f->cs = hk_cs_create(cmd, false);
   if (!cs)
      abort();
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   cs->stats.cmds = 1;
   cs->tib.nr_samples = 1;
   cs->cr.width = cs->cr.height = 128;
   cs->cr.layers = 1;
   cs->m5_shader_writes_memory = writes_memory;
   hk_sync_end_rendering(cmd, false);

   /* As hk_CmdEndRendering2KHR() leaves it. */
   struct hk_pass_merge_candidate *m = &cmd->pass_merge;
   m->valid = true;
   m->cs = cs;
   m->resume_current = m->after_current = cs->current;
   m->end = cs->end;
   m->next_seq = cmd->sync.next_seq;
   m->sync_epoch = cmd->sync.epoch;
   m->render.area = f->info.renderArea;
   m->render.layer_count = 1;
   m->render.color_att_count = 1;
   m->render.tilebuffer.nr_samples = 1;
   m->render.cr.width = m->render.cr.height = 128;
   m->render.cr.layers = 1;
   m->render.cr.whole_attachments = true;
   m->render.zls_precise = true;
   m->render.color_att[0] = (struct hk_attachment){
      .iview = &f->view,
      .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
      .layout = layout,
      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
   };
   return f;
}

static void
fixture_destroy(struct fixture *f)
{
   list_for_each_entry_safe(struct hk_cs, cs, &f->cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f->pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&f->cmd.sync_pass_records);
   util_dynarray_fini(&f->cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&f->cmd.render_pack_undef_alias_images);
   free(f);
}

static VkAccessFlags2
src_access(VkPipelineStageFlags2 stages)
{
   return stages == COLOR ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                          : VK_ACCESS_2_MEMORY_WRITE_BIT;
}

static VkAccessFlags2
dst_access(VkPipelineStageFlags2 stages)
{
   return stages == COLOR ? VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                          : VK_ACCESS_2_MEMORY_READ_BIT;
}

/* Records a sequence, each command with barriers of one type. */
static void
record(struct fixture *f, const struct barrier *b, unsigned count,
       enum barrier_type type)
{
   for (unsigned i = 0; i < count && b[i].src;) {
      VkMemoryBarrier2 memory[4];
      VkBufferMemoryBarrier2 buffer[4];
      VkImageMemoryBarrier2 image[4];
      unsigned n = 0;
      do {
         memory[n] = (VkMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = b[i].src,
            .srcAccessMask = src_access(b[i].src),
            .dstStageMask = b[i].dst,
            .dstAccessMask = dst_access(b[i].dst),
         };
         buffer[n] = (VkBufferMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = b[i].src,
            .srcAccessMask = src_access(b[i].src),
            .dstStageMask = b[i].dst,
            .dstAccessMask = dst_access(b[i].dst),
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .size = VK_WHOLE_SIZE,
         };
         /* An image other than the attachment. */
         image[n] = (VkImageMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = b[i].src,
            .srcAccessMask = src_access(b[i].src),
            .dstStageMask = b[i].dst,
            .dstAccessMask = dst_access(b[i].dst),
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&f->other),
         };
         n++;
      } while (++i < count && b[i].src && b[i].joined);

      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = type == MEMORY ? n : 0,
         .pMemoryBarriers = memory,
         .bufferMemoryBarrierCount = type == BUFFER ? n : 0,
         .pBufferMemoryBarriers = buffer,
         .imageMemoryBarrierCount = type == IMAGE ? n : 0,
         .pImageMemoryBarriers = image,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep);
   }
}

static bool
continues(struct fixture *f)
{
   return hk_m5_pass_merge_begin_ex(&f->cmd, &f->info, false);
}

/* Ends the instance that continues() began. */
static void
end_instance(struct fixture *f, bool writes_memory)
{
   f->cs->m5_shader_writes_memory |= writes_memory;
   const VkRenderingEndInfoKHR end = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR,
   };
   f->cs->stats.cmds++;
   f->cs->uploaded_scissor = f->cs->uploaded_zbias = 1;
   hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(&f->cmd), &end);
}

static void
test_sequence(enum agx_chip chip, const struct sequence *s,
              enum barrier_type type)
{
   const char *type_name = type_names[type];

   /* The first instance writes a buffer. The second may read it if it comes
    * after the first, so it needs a stream of its own. */
   struct fixture *f =
      fixture_create(chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true);
   record(f, s->barriers, ARRAY_SIZE(s->barriers), type);
   CHECK(f->cmd.pass_merge.valid, "chip %u, %s %s", chip, type_name, s->name);
   CHECK(f->cmd.pass_merge.ordered == s->ordered, "chip %u, %s %s", chip,
         type_name, s->name);
   CHECK(f->cmd.pass_merge.non_local_src == s->non_local_src,
         "chip %u, %s %s", chip, type_name, s->name);
   CHECK(continues(f) == !s->ordered, "chip %u, %s %s", chip, type_name,
         s->name);
   fixture_destroy(f);

   /* It writes only its attachment, which no descriptor may name: nothing the
    * second instance reads depends on the order. */
   f = fixture_create(chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, false);
   record(f, s->barriers, ARRAY_SIZE(s->barriers), type);
   CHECK(continues(f), "chip %u, %s %s", chip, type_name, s->name);
   CHECK(f->cs->m5_ordered == s->ordered, "chip %u, %s %s", chip, type_name,
         s->name);
   fixture_destroy(f);
}

/* The second instance may sample the attachment that the first one rendered:
 * its vertex work, too, has to wait for the first one's fragment work. */
static void
test_attachment_read(enum agx_chip chip)
{
   static const struct barrier chain[] = {{COLOR, CS}, {CS, FS}};
   static const struct barrier no_chain[] = {{COLOR, CS}, {COPY, FS}};

   for (unsigned i = 0; i < 2; ++i) {
      struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
      f->cmd.state.gfx.descriptors.buffer_active = 1;
      record(f, i ? no_chain : chain, 2, MEMORY);
      CHECK(continues(f) == (i != 0), "chip %u, %s", chip,
            i ? "no chain" : "chain");
      fixture_destroy(f);
   }
}

/* Whether a draw with a fragment shader that writes memory would end the open
 * stream first (hk_flush_gfx_state()). */
static bool
writing_draw_splits(struct fixture *f)
{
   struct hk_api_shader *fs = calloc(
      1, sizeof(*fs) + sizeof(struct hk_shader));
   if (!fs)
      abort();
   fs->vk.stage = MESA_SHADER_FRAGMENT;
   fs->variants[0].info.writes_external_memory = true;

   struct hk_api_shader **slot =
      &f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT];
   *slot = fs;
   const bool splits =
      f->cs->m5_ordered && hk_m5_ordered_draw_hazard(&f->cmd) != NULL;
   *slot = NULL;
   free(fs);
   return splits;
}

/* Three instances A, B and C, with B continuing in A's stream. C needs a stream
 * of its own only if it comes after an instance that wrote memory. */
static void
test_across_instance(enum agx_chip chip)
{
   enum { A = 1, B = 2 };
   static const struct {
      const char *name;
      struct barrier ab, bc[2];
      /* The instances that C comes after. */
      unsigned after;
   } cases[] = {
      /* From A across B: B comes after the first barrier. */
      {"FS>CS B CS>FS", {FS, CS}, {{CS, FS}}, A},
      {"FS>COPY B XFER>VS", {FS, COPY}, {{XFER, VS}}, A},
      {"FS>CS B CS>COPY COPY>VS", {FS, CS}, {{CS, COPY}, {COPY, VS}}, A},
      /* A second chain starts at B, but ends elsewhere. */
      {"FS>CS B {FS>COPY CS>FS}",
       {FS, CS}, {{FS, COPY}, {CS, FS, true}}, A},
      {"FS>CS B FS>COPY CS>FS", {FS, CS}, {{FS, COPY}, {CS, FS}}, A},
      /* From B, and so from A too. */
      {"FS>CS B FS>FS", {FS, CS}, {{FS, FS}}, A | B},
      {"CS>CS B FS>VS", {CS, CS}, {{FS, VS}}, A | B},
      {"FS>CS B FS>COPY COPY>FS", {FS, CS}, {{FS, COPY}, {COPY, FS}}, A | B},
      {"FS>CS B FS>CS CS>FS", {FS, CS}, {{FS, CS}, {CS, FS}}, A | B},
      /* None. */
      {"FS>CS B COPY>FS", {FS, CS}, {{COPY, FS}}, 0},
      {"CS>CS B CS>FS", {CS, CS}, {{CS, FS}}, 0},
      {"FS>HOST B HOST>FS", {FS, HOST}, {{HOST, FS}}, 0},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned writers = 0; writers <= (A | B); ++writers) {
         const char *name = cases[i].name;
         struct fixture *f = fixture_create(
            chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, writers & A);
         record(f, &cases[i].ab, 1, MEMORY);
         const bool second = continues(f);
         CHECK(second, "chip %u, %s, writers %u", chip, name, writers);
         if (second) {
            end_instance(f, writers & B);
            CHECK(f->cmd.vk.record_result == VK_SUCCESS,
                  "chip %u, %s, writers %u", chip, name, writers);
            CHECK(f->cmd.pass_merge.valid && f->cmd.pass_merge.cs == f->cs,
                  "chip %u, %s, writers %u", chip, name, writers);
            record(f, cases[i].bc, ARRAY_SIZE(cases[i].bc), MEMORY);
            CHECK(f->cmd.pass_merge.ordered == (cases[i].after != 0),
                  "chip %u, %s, writers %u", chip, name, writers);
            const bool third = continues(f);
            CHECK(third == !(cases[i].after & writers),
                  "chip %u, %s, writers %u", chip, name, writers);
            /* Merged, C still must not write what an earlier instance reads. */
            if (third)
               CHECK(writing_draw_splits(f) == (cases[i].after != 0),
                     "chip %u, %s, writers %u", chip, name, writers);
         }
         fixture_destroy(f);
      }
   }
}

/* Moving an inactive resident attachment of Pass 1 to a descriptor-readable
 * layout across a compute-targeted barrier must drop layout_proof so Pass 2
 * cannot sample stale DRAM, while unrelated images and non-overlapping mips
 * keep layout_proof and still merge. */
static void
test_barrier_layout_transition(enum agx_chip chip)
{
   /* Case 1: Pass 1 renders X + Y (both COLOR_ATTACHMENT_OPTIMAL).
    * Barrier 1 moves Y -> GENERAL (dst=CS); Barrier 2 chains ALL_COMMANDS -> FS.
    * Pass 2 renders X only: refused when descriptors may name Y, merged with
    * m5_layout_proof=false when no descriptor is bound (and later bind splits). */
   for (unsigned bound = 0; bound <= 1; ++bound) {
      struct fixture *f = fixture_create(
         chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, false);
      struct hk_image_view view_y = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
            .image = &f->other.vk,
            .view_type = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
         },
      };
      f->cmd.pass_merge.render.color_att_count = 2;
      f->cmd.pass_merge.render.color_att[1] = (struct hk_attachment){
         .iview = &view_y,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };

      const VkImageMemoryBarrier2 img_b = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&f->other),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &img_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep1);
      CHECK(f->cmd.pass_merge.valid && f->cmd.pass_merge.att_descriptor_reachable,
            "chip %u, Y->GENERAL sets att_descriptor_reachable", chip);

      const VkMemoryBarrier2 mem_b = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      };
      const VkDependencyInfo dep2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mem_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep2);
      f->cmd.state.gfx.descriptors.buffer_active = bound;

      const bool merged = continues(f);
      CHECK(merged == !bound, "chip %u, Y->GENERAL bound=%u merged=%u",
            chip, bound, merged);
      if (merged) {
         CHECK(!f->cs->m5_layout_proof && f->cs->m5_att_descriptor_reachable,
               "chip %u, merged without descriptors drops layout_proof", chip);
         hk_m5_pass_merge_note_set_bind(&f->cmd);
         CHECK(f->cmd.state.m5_ordered_split,
               "chip %u, later set bind splits merged stream", chip);
      }
      fixture_destroy(f);
   }

   /* Case 2 (fast-path control): transitioning an unrelated image Z or a
    * non-overlapping mip level of Y leaves att_descriptor_reachable false and
    * preserves layout_proof so Pass 2 still merges with descriptors bound. */
   for (unsigned non_overlap_mip = 0; non_overlap_mip <= 1; ++non_overlap_mip) {
      struct fixture *f = fixture_create(
         chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, false);
      struct hk_image unrelated = {0};
      image_init(f, &unrelated, 0x30000000);
      struct hk_image_view view_y = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
            .image = &f->other.vk,
            .view_type = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
         },
      };
      f->cmd.pass_merge.render.color_att_count = 2;
      f->cmd.pass_merge.render.color_att[1] = (struct hk_attachment){
         .iview = &view_y,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };

      const VkImageMemoryBarrier2 img_b = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(non_overlap_mip ? &f->other : &unrelated),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,
                              non_overlap_mip ? 1u : 0u, 1, 0, 1},
      };
      const VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &img_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep1);
      CHECK(f->cmd.pass_merge.valid && !f->cmd.pass_merge.att_descriptor_reachable,
            "chip %u, control non_overlap_mip=%u keeps att_descriptor_reachable=false",
            chip, non_overlap_mip);

      const VkMemoryBarrier2 mem_b = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      };
      const VkDependencyInfo dep2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mem_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep2);
      f->cmd.state.gfx.descriptors.buffer_active = 1;
      CHECK(continues(f) && f->cs->m5_layout_proof,
            "chip %u, control non_overlap_mip=%u keeps merge and layout_proof",
            chip, non_overlap_mip);
      fixture_destroy(f);
   }

   /* Case 3: depth attachment moved to GENERAL sets att_descriptor_reachable,
    * whereas DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL keeps depth exclusive. */
   for (unsigned expose = 0; expose <= 1; ++expose) {
      struct fixture *f = fixture_create(
         chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, false);
      struct hk_image_view view_d = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
            .image = &f->other.vk,
            .view_type = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_D32_SFLOAT,
            .aspects = VK_IMAGE_ASPECT_DEPTH_BIT,
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
         },
      };
      f->cmd.pass_merge.render.depth_att = (struct hk_attachment){
         .iview = &view_d,
         .vk_format = VK_FORMAT_D32_SFLOAT,
         .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkImageMemoryBarrier2 img_b = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .newLayout = expose ? VK_IMAGE_LAYOUT_GENERAL
                             : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
         .image = hk_image_to_handle(&f->other),
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &img_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep1);
      CHECK(f->cmd.pass_merge.att_descriptor_reachable == (expose != 0),
            "chip %u, depth expose=%u", chip, expose);
      fixture_destroy(f);
   }

   /* Case 4: VK_IMAGE_TYPE_3D slice view (base_array_layer=2) must overlap a
    * 3D image barrier with baseArrayLayer=0, layerCount=1 on the same mip,
    * while a non-overlapping mip still keeps att_descriptor_reachable=false. */
   for (unsigned diff_mip = 0; diff_mip <= 1; ++diff_mip) {
      struct fixture *f = fixture_create(
         chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, false);
      f->other.vk.image_type = VK_IMAGE_TYPE_3D;
      struct hk_image_view view_3d = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
            .image = &f->other.vk,
            .view_type = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 2,
            .layer_count = 1,
         },
      };
      f->cmd.pass_merge.render.color_att_count = 2;
      f->cmd.pass_merge.render.color_att[1] = (struct hk_attachment){
         .iview = &view_3d,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkImageMemoryBarrier2 img_b = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&f->other),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, diff_mip, 1, 0, 1},
      };
      const VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &img_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep1);
      CHECK(f->cmd.pass_merge.att_descriptor_reachable == !diff_mip,
            "chip %u, 3D slice view diff_mip=%u", chip, diff_mip);
      fixture_destroy(f);
   }
}

int
main(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G15G, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned t = 0; t < BARRIER_TYPES; ++t) {
         for (unsigned i = 0; i < ARRAY_SIZE(chains); ++i)
            test_sequence(chips[c], &chains[i], t);
         for (unsigned i = 0; i < ARRAY_SIZE(no_chains); ++i)
            test_sequence(chips[c], &no_chains[i], t);
         /* A buffer barrier orders more than attachment operations. */
         for (unsigned i = 0; t != BUFFER && i < ARRAY_SIZE(attachment_only);
              ++i)
            test_sequence(chips[c], &attachment_only[i], t);
      }
      test_attachment_read(chips[c]);
      test_across_instance(chips[c]);
      test_barrier_layout_transition(chips[c]);
   }

   printf("hk_pass_merge_order: %u checks, %u failed\n", checks, failures);
   return failures != 0;
}
