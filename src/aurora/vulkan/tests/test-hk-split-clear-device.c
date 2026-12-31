/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * What a pass clears but doesn't store has to survive a split of the pass (run
 * under the no-op DRM shim, one run per chip).
 *
 * If the driver has to end a stream in the middle of a pass, that stream stores
 * all attachments and the next one loads them. The background program and the
 * depth hardware clear an attachment in the first stream, but tiles without
 * geometry are skipped unless the stream processes empty tiles. So the first
 * stream of a split pass has to do that if it clears anything this way. A pass
 * in one piece must not, unless it stores what it clears.
 *
 * The hardware can split a stream as well, if the tiler heap runs out. So every
 * pass that clears anything this way asks for empty tiles in that case, whether
 * it stores the clear or not.
 *
 * On some chips a tile without geometry only takes the first 8 bytes of a
 * multisample color that the background program clears. That counts over all
 * colors of the pass. If the cleared ones don't fit, a draw has to clear them,
 * whether the pass stores them or not. If they do, the pass must not pay for
 * a draw.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "vk_format.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>

static const char *context = "setup";
static unsigned failures;

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, context,  \
                 #cond);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *dev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

#define SIZE 256

#define C  VK_IMAGE_ASPECT_COLOR_BIT
#define Z  VK_IMAGE_ASPECT_DEPTH_BIT
#define S  VK_IMAGE_ASPECT_STENCIL_BIT
#define ZS (Z | S)

static const struct test {
   const char *name;
   VkImageAspectFlags attached;
   VkImageAspectFlags cleared; /* the others are loaded */
   VkImageAspectFlags stored;
   /* The render area is smaller than the images: a draw clears. */
   bool part;
   /* Depth and stencil that no draw tests or writes. */
   VkImageAspectFlags untouched;
   /* Load and store operation NONE: no draw writes it, and what is in memory
    * has to stay. */
   VkImageAspectFlags kept;
   /* RGBA32F: with several samples some chips clear it with a draw. */
   bool wide;
   /* 0 for one */
   unsigned layers;
   /* Follows a pass that only has the depth image. From G15 on the driver
    * merges the two: the clear of the color goes into its stream. */
   bool follows;
   /* A buffer marker or a timestamp in the pass, and a first stream without
    * draws. */
   bool marker;
   bool timestamp;
   /* Resumes a suspended pass. In the same command buffer the driver goes on in
    * the stream of the suspended pass. */
   enum { NOT_RESUMED, SAME_BUFFER, NEXT_BUFFER } resumes;
} tests[] = {
   {"depth not stored", C | Z, Z, C},
   {"stencil not stored", C | S, S, C},
   {"depth and stencil not stored", C | ZS, ZS, C},
   {"only depth stored", C | ZS, ZS, C | Z},
   {"only stencil stored", C | ZS, ZS, C | S},
   {"color not stored", C | Z, C, Z},
   {"nothing stored", C | ZS, C | ZS, 0},
   {"only depth, not stored", Z, Z, 0},
   /* These process empty tiles anyway. */
   {"color stored, depth not", C | Z, C | Z, C},
   {"depth stored", C | Z, Z, C | Z},
   /* Nothing to keep. */
   {"loaded and stored", C | ZS, 0, C | ZS},
   {"loaded, depth not stored", C | ZS, 0, C},
   {"depth not stored, untouched", C | Z, Z, C, .untouched = Z},
   {"both not stored, only depth touched", C | ZS, ZS, C, .untouched = S},
   {"both not stored, untouched", C | ZS, ZS, C, .untouched = ZS},
   {"depth not stored, part", C | Z, Z, C, .part = true},
   {"nothing stored, part", C | ZS, C | ZS, 0, .part = true},
   {"wide color stored, depth not", C | ZS, C | ZS, C, .wide = true},
   {"wide color stored, depth loaded", C | Z, C, C | Z, .wide = true},
   {"wide color not stored", C | Z, C, Z, .wide = true},
   {"wide color, nothing stored", C | ZS, C | ZS, 0, .wide = true},
   {"wide color not stored, part", C | Z, C, Z, .part = true, .wide = true},
   {"wide color loaded, nothing stored", C | Z, Z, 0, .wide = true},
   {"wide color kept, nothing stored", C | Z, Z, 0, .wide = true, .kept = C},
   /* Draws only test what is kept. */
   {"depth kept, stencil not stored", C | ZS, S, C, .kept = Z},
   {"stencil kept, depth not stored", C | ZS, Z, C, .kept = S},
   {"stencil kept, untouched", C | ZS, Z, C, .kept = S, .untouched = S},
   {"color not stored, second pass", C | Z, C, Z, .follows = true},
   {"color stored, second pass", C | Z, C, C | Z, .follows = true},
   {"depth not stored, marker", C | Z, Z, C, .marker = true},
   {"nothing stored, marker", C | ZS, C | ZS, 0, .marker = true},
   {"depth not stored, timestamp", C | Z, Z, C, .timestamp = true},
   {"nothing stored, timestamp", C | ZS, C | ZS, 0, .timestamp = true},
   {"depth not stored, layers", C | Z, Z, C, .layers = 3},
   {"color stored, depth not, layers", C | Z, C | Z, C, .layers = 3},
   {"nothing stored, layers", C | ZS, C | ZS, 0, .layers = 3},
   {"loaded and stored, layers", C | ZS, 0, C | ZS, .layers = 3},
   {"depth not stored, part, layers", C | Z, Z, C, .part = true, .layers = 3},
   {"wide color loaded, layers", C | Z, Z, C, .wide = true, .layers = 3},
   {"wide color stored, layers", C | ZS, C | ZS, C, .wide = true, .layers = 3},
   {"wide color not stored, layers", C | Z, C, Z, .wide = true, .layers = 3},
   {"nothing stored, resumed", C | ZS, C | ZS, 0, .resumes = SAME_BUFFER},
   {"nothing stored, next buffer", C | ZS, C | ZS, 0, .resumes = NEXT_BUFFER},
};

#define RGBA8 VK_FORMAT_R8G8B8A8_UNORM
#define HALF  VK_FORMAT_R16G16B16A16_SFLOAT
#define FULL  VK_FORMAT_R32G32B32A32_SFLOAT

#define LOAD  VK_ATTACHMENT_LOAD_OP_LOAD
#define CLEAR VK_ATTACHMENT_LOAD_OP_CLEAR
#define ANY   VK_ATTACHMENT_LOAD_OP_DONT_CARE
#define STORE VK_ATTACHMENT_STORE_OP_STORE
#define DROP  VK_ATTACHMENT_STORE_OP_DONT_CARE

#define MAX_COLORS 3

/* Passes with several colors and no depth. Each clears at least one color. */
static const struct colors_test {
   const char *name;
   struct {
      VkFormat format;
      VkAttachmentLoadOp load;
      VkAttachmentStoreOp store;
   } color[MAX_COLORS];
   /* The cleared colors have more than 8 bytes a sample. */
   bool wide;
} colors_tests[] = {
   /* The pass of #3995: a later draw reads the second color. */
   {"narrow stored, wide not", {{RGBA8, CLEAR, STORE}, {FULL, CLEAR, DROP}},
    true},
   {"wide not stored", {{FULL, CLEAR, DROP}}, true},
   {"two halves, none stored", {{HALF, CLEAR, DROP}, {HALF, CLEAR, DROP}},
    true},
   {"two halves, one stored", {{HALF, CLEAR, STORE}, {HALF, CLEAR, DROP}},
    true},
   {"half and narrow, none stored", {{HALF, CLEAR, DROP}, {RGBA8, CLEAR, DROP}},
    true},
   {"three narrow, one not stored",
    {{RGBA8, CLEAR, STORE}, {RGBA8, CLEAR, STORE}, {RGBA8, CLEAR, DROP}},
    true},
   {"narrow loaded, wide not stored",
    {{RGBA8, LOAD, STORE}, {FULL, CLEAR, DROP}}, true},
   {"narrow undefined, wide not stored",
    {{RGBA8, ANY, STORE}, {FULL, CLEAR, DROP}}, true},
   {"all stored", {{RGBA8, CLEAR, STORE}, {FULL, CLEAR, STORE}}, true},
   /* Every tile can take these. */
   {"narrow not stored", {{RGBA8, CLEAR, DROP}}},
   {"half not stored", {{HALF, CLEAR, DROP}}},
   {"two narrow, one stored", {{RGBA8, CLEAR, STORE}, {RGBA8, CLEAR, DROP}}},
   {"two narrow, none stored", {{RGBA8, CLEAR, DROP}, {RGBA8, CLEAR, DROP}}},
   /* And these, if the cleared colors come first in the tile. */
   {"wide undefined, narrow not stored",
    {{FULL, ANY, STORE}, {RGBA8, CLEAR, DROP}}},
   {"wide undefined, two narrow, one stored",
    {{FULL, ANY, STORE}, {RGBA8, CLEAR, STORE}, {RGBA8, CLEAR, DROP}}},
   {"half undefined, half not stored",
    {{HALF, ANY, STORE}, {HALF, CLEAR, DROP}}},
};

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static struct target
create_target(VkFormat format, VkSampleCountFlagBits samples, unsigned layers)
{
   struct target t;
   const VkImageAspectFlags aspects = vk_format_aspects(format);
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = layers,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = aspects & ZS ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                            : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &t.image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, t.image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &t.memory) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, t.image, t.memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = t.image,
      .viewType =
         layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspects, 0, 1, 0, layers},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &t.view) == VK_SUCCESS);
   return t;
}

static void
destroy_target(struct target *t)
{
   PROC(DestroyImageView)(device, t->view, NULL);
   PROC(DestroyImage)(device, t->image, NULL);
   PROC(FreeMemory)(device, t->memory, NULL);
}

static VkBuffer marker_buffer;
static VkDeviceMemory marker_memory;

static void
create_marker_buffer(void)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &marker_buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, marker_buffer, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &marker_memory) ==
         VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(device, marker_buffer, marker_memory, 0) ==
         VK_SUCCESS);
}

static VkQueryPool query_pool;

static VkCommandBuffer
begin_command_buffer(VkCommandPool pool)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);
   return cb;
}

/* Whether a stream is still part of the command buffer. */
static bool
recorded(struct hk_cmd_buffer *cmd, const struct hk_cs *stream)
{
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs == stream)
         return true;
   }
   return false;
}

static VkRenderingAttachmentInfo
attachment(const struct test *t, VkImageView view, VkImageAspectFlags aspect)
{
   return (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = t->cleared & aspect ? VK_ATTACHMENT_LOAD_OP_CLEAR
                : t->kept & aspect  ? VK_ATTACHMENT_LOAD_OP_NONE
                                    : VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = t->stored & aspect ? VK_ATTACHMENT_STORE_OP_STORE
                 : t->kept & aspect ? VK_ATTACHMENT_STORE_OP_NONE
                                    : VK_ATTACHMENT_STORE_OP_DONT_CARE,
   };
}

/* Pretend that a draw used the attachments. */
static struct hk_cs *
draw(struct hk_cmd_buffer *cmd, const struct test *t)
{
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false);
   CHECK(cs);
   cs->stats.cmds++;
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   render->g17p_zls_touched |= t->attached & ZS & ~t->untouched;
   render->g17p_zls_written |= t->attached & ZS & ~t->untouched & ~t->kept;
   render->color_written = !!(t->attached & C & ~t->kept);
   return cs;
}

/* A pass in the given number of streams. If it is closed, the last of them ends
 * before the pass does, as with a barrier after the last draw. */
static void
check_pass(VkCommandPool pool, const struct test *t,
           VkSampleCountFlagBits samples, unsigned streams, bool closed)
{
   const enum agx_chip chip = dev->dev.chip;
   const unsigned layers = MAX2(t->layers, 1);
   struct target color =
      create_target(t->wide ? VK_FORMAT_R32G32B32A32_SFLOAT
                            : VK_FORMAT_R8G8B8A8_UNORM, samples, layers);
   struct target zs =
      create_target(VK_FORMAT_D32_SFLOAT_S8_UINT, samples, layers);
   const VkRenderingAttachmentInfo color_att = attachment(t, color.view, C);
   const VkRenderingAttachmentInfo z_att = attachment(t, zs.view, Z);
   const VkRenderingAttachmentInfo s_att = attachment(t, zs.view, S);
   VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = t->part ? (VkRect2D){{40, 24}, {SIZE / 2, SIZE / 2}}
                            : (VkRect2D){{0, 0}, {SIZE, SIZE}},
      .layerCount = layers,
      .colorAttachmentCount = !!(t->attached & C),
      .pColorAttachments = &color_att,
      .pDepthAttachment = t->attached & Z ? &z_att : NULL,
      .pStencilAttachment = t->attached & S ? &s_att : NULL,
   };

   VkCommandBuffer cb = begin_command_buffer(pool), previous = VK_NULL_HANDLE;
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);

   struct hk_cs *before = NULL;
   if (t->follows) {
      VkRenderingInfo depth_only = info;
      depth_only.colorAttachmentCount = 0;
      PROC(CmdBeginRendering)(cb, &depth_only);
      before = draw(cmd, t);
      PROC(CmdEndRendering)(cb);
   }
   if (t->resumes) {
      info.flags = VK_RENDERING_SUSPENDING_BIT;
      PROC(CmdBeginRendering)(cb, &info);
      before = draw(cmd, t);
      PROC(CmdEndRendering)(cb);
      info.flags = VK_RENDERING_RESUMING_BIT;
   }
   if (t->resumes == NEXT_BUFFER) {
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      previous = cb;
      cb = begin_command_buffer(pool);
      cmd = hk_cmd_buffer_from_handle(cb);
   }

   PROC(CmdBeginRendering)(cb, &info);
   /* A resumed pass only opens a stream when it draws. */
   CHECK(!cmd->current_cs.gfx == (t->resumes == NEXT_BUFFER));
   struct hk_cs *first = hk_cmd_buffer_get_cs(cmd, false), *last = first;
   CHECK(first);
   /* If tiles without geometry can't load a wide color, it stays in memory. At
    * 2x that depends on the chip. */
   if (t->wide && !(t->cleared & C) && samples > 1) {
      CHECK(agx_tilebuffer_spills(&cmd->state.gfx.render.tilebuffer) ==
            agx_chip_uncovered_tile_ms_reload_defect(
               chip, dev->dev.params.chip_id, samples));
   }
   /* With several layers the submission asks for both flags. */
   CHECK(first->cr.layers == layers);
   const bool merged = first == before;
   CHECK(merged || !t->follows || samples > 1 || !agx_chip_agx3_path(chip));
   CHECK(!t->resumes || merged == (t->resumes == SAME_BUFFER));
   const bool in_one_piece = first->cr.process_empty_tiles;
   if (t->marker) {
      PROC(CmdWriteBufferMarker2AMD)(cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                                     marker_buffer, 0, 1);
      CHECK(cmd->sync.in_pass_marker_cs && cmd->current_cs.gfx == first);
   }
   if (t->timestamp) {
      PROC(CmdWriteTimestamp2)(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               query_pool, 0);
      CHECK(first->timestamp.end.handle && cmd->current_cs.gfx == first);
   }
   if (!(t->marker || t->timestamp) || streams == 1)
      CHECK(draw(cmd, t) == first);
   bool dropped = false;
   for (unsigned i = 1; i < streams; ++i) {
      hk_cmd_buffer_end_graphics(cmd);
      if (!recorded(cmd, first)) {
         dropped = true;
         break;
      }
      last = draw(cmd, t);
      CHECK(last != first);
   }
   if (closed) {
      hk_cmd_buffer_end_graphics(cmd);
      CHECK(!cmd->current_cs.gfx);
   }
   PROC(CmdEndRendering)(cb);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));

   /* Why it matters: the first stream stores what draws use, and the next one
    * loads it, whatever the pass asks for. */
   if (last != first && !dropped) {
      const VkImageAspectFlags used = t->attached & ~t->untouched & ~t->kept;
      agx_unpack(NULL, &first->cr.zls_control, ZLS_CONTROL, stored);
      agx_unpack(NULL, &last->cr.zls_control, ZLS_CONTROL, loaded);
      CHECK(!(used & Z) || (stored.z_store && loaded.z_load));
      CHECK(!(used & S) || (stored.s_store && loaded.s_load));
   }

   /* If the hardware splits a stream, it stores every plane that the stream
    * has, so a plane that has to survive the pass is loaded. One that no draw
    * uses isn't there at all. */
   agx_unpack(NULL, &first->cr.zls_control, ZLS_CONTROL, zls);
   const VkImageAspectFlags loads = (zls.z_load ? Z : 0) | (zls.s_load ? S : 0);
   const VkImageAspectFlags has = (first->cr.depth.buffer ? Z : 0) |
                                  (first->cr.stencil.buffer ? S : 0);
   const VkImageAspectFlags tested = t->kept & ZS & ~t->untouched;
   const bool keeps_planes = (loads & t->kept & ZS) == tested &&
                             (has & t->kept & ZS) == tested;

   /* What the clear needs: a tile without geometry has to be written if the
    * pass stores the attachment, or if a later stream loads it again. A
    * suspended pass stores everything, and the one that resumes it only clears
    * if it goes on in the same stream. */
   const VkImageAspectFlags cleared =
      t->part || (t->resumes && !merged) ? 0 : t->cleared;
   const VkImageAspectFlags stored = t->resumes ? t->attached : t->stored;
   const bool drawn_clear = t->wide && (t->cleared & C) && samples > 1 &&
                            agx_chip_uncovered_tile_ms_defect(chip);
   const bool stores_clear = cleared & stored & ~(drawn_clear ? C : 0);
   const bool keeps_clear =
      streams > 1 && !drawn_clear && (cleared & ~stored & ~t->untouched);
   const bool empty = first->cr.process_empty_tiles;
   /* What a split by the hardware needs. */
   const bool if_split = first->cr.split_empty_tiles;
   /* AGX2 also asks for them where a draw clears what the pass stores. */
   const bool ok =
      !dropped && keeps_planes &&
      in_one_piece ==
         (stores_clear || (t->part && (t->cleared & t->stored) &&
                           !agx_chip_agx3_path(chip))) &&
      empty == (in_one_piece || keeps_clear) &&
      if_split == (!drawn_clear && (cleared & (stored | ~t->untouched))) &&
      (last == first ||
       !(last->cr.process_empty_tiles || last->cr.split_empty_tiles)) &&
      (!t->resumes || before->cr.process_empty_tiles);
   printf("%s %ux %-36s %u streams%s%s, first one: empty tiles %s%s%s\n",
          agx_chip_name(chip), samples, t->name, streams,
          closed ? ", closed" : "", merged ? ", merged" : "",
          dropped ? "lost" : empty ? "processed" : "skipped",
          if_split ? ", hardware split keeps clears" : "",
          ok ? "" : "   WRONG");
   failures += !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   if (previous)
      PROC(FreeCommandBuffers)(device, pool, 1, &previous);
   destroy_target(&color);
   destroy_target(&zs);
}

/* A pass with several colors in one stream or two. A draw has to clear them
 * where a tile without geometry would lose a part of the clear, and only there.
 */
static void
check_colors(VkCommandPool pool, const struct colors_test *t,
             VkSampleCountFlagBits samples, bool split)
{
   const enum agx_chip chip = dev->dev.chip;
   const struct test draws_first = {.attached = C};
   struct target targets[MAX_COLORS];
   VkRenderingAttachmentInfo atts[MAX_COLORS];
   bool stores_clear = false, drops_clear = false;
   unsigned count = 0;
   for (; count < MAX_COLORS && t->color[count].format; ++count) {
      const bool clear = t->color[count].load == CLEAR;
      stores_clear |= clear && t->color[count].store == STORE;
      drops_clear |= clear && t->color[count].store == DROP;
      targets[count] = create_target(t->color[count].format, samples, 1);
      atts[count] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = targets[count].view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = t->color[count].load,
         .storeOp = t->color[count].store,
         .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
      };
   }
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = count,
      .pColorAttachments = atts,
   };

   VkCommandBuffer cb = begin_command_buffer(pool);
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   PROC(CmdBeginRendering)(cb, &info);
   struct hk_cs *const first = cmd->current_cs.gfx, *last = first;
   CHECK(first);
   const bool drawn = first->stats.cmds != 0;
   const struct agx_tilebuffer_layout tib = cmd->state.gfx.render.tilebuffer;
   const bool spills = agx_tilebuffer_spills(&tib);
   bool fits = true;
   for (unsigned i = 0; i < count; ++i) {
      if (t->color[i].load == CLEAR && !tib.spilled[i]) {
         fits &= agx_tilebuffer_offset_B(&tib, i) +
                    agx_tilebuffer_format_size_B(tib.logical_format[i]) <=
                 AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE;
      }
   }

   CHECK(draw(cmd, &draws_first) == first);
   if (split) {
      hk_cmd_buffer_end_graphics(cmd);
      CHECK(recorded(cmd, first));
      last = draw(cmd, &draws_first);
      CHECK(last != first);
   }
   PROC(CmdEndRendering)(cb);
   const bool records = !vk_command_buffer_has_error(&cmd->vk);

   /* From M3 on, a draw also clears if a color isn't in the tile. */
   const bool loses = samples > 1 && agx_chip_uncovered_tile_ms_defect(chip);
   const bool wants_draw =
      (loses && t->wide) ||
      (samples > 1 && spills && agx_chip_agx3_path(chip));
   const bool empty = first->cr.process_empty_tiles;
   const bool if_split = first->cr.split_empty_tiles;
   const bool ok =
      records && drawn == wants_draw && (drawn || !loses || fits) &&
      empty == (!drawn && (stores_clear || (split && drops_clear))) &&
      if_split == !drawn &&
      (last == first ||
       !(last->cr.process_empty_tiles || last->cr.split_empty_tiles));
   printf("%s %ux %-38s %u streams, %u bytes a sample%s: %s, first one: empty "
          "tiles %s%s%s%s\n",
          agx_chip_name(chip), samples, t->name, split ? 2 : 1,
          tib.sample_size_B, spills ? ", spills" : "",
          drawn ? "a draw clears" : "the tile clears",
          empty ? "processed" : "skipped",
          if_split ? ", hardware split keeps clears" : "",
          records ? "" : ", doesn't record", ok ? "" : "   WRONG");
   failures += !ok;

   if (records)
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   for (unsigned i = 0; i < count; ++i)
      destroy_target(&targets[i]);
}

/* A pass that clears and stores depth and stencil, and a second one that clears
 * the given aspects again. Where the driver sees that nobody can read what the
 * first one stored, it drops those stores, and with them the empty tiles. The
 * draws of the first pass still need its clear after a hardware split. */
static void
check_dropped_store(VkCommandPool pool, VkSampleCountFlagBits samples,
                    VkImageAspectFlags again)
{
   const struct test first_pass = {.attached = C | ZS, .cleared = ZS,
                                   .stored = C | ZS};
   const struct test second_pass = {.attached = C | ZS, .cleared = again,
                                    .stored = C | ZS};
   struct target color = create_target(VK_FORMAT_R8G8B8A8_UNORM, samples, 1);
   struct target zs = create_target(VK_FORMAT_D32_SFLOAT_S8_UINT, samples, 1);
   VkCommandBuffer cb = begin_command_buffer(pool);
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);

   struct hk_cs *streams[2];
   bool processed = false, drops = false;
   for (unsigned i = 0; i < 2; ++i) {
      const struct test *t = i ? &second_pass : &first_pass;
      const VkRenderingAttachmentInfo color_att = attachment(t, color.view, C);
      const VkRenderingAttachmentInfo z_att = attachment(t, zs.view, Z);
      const VkRenderingAttachmentInfo s_att = attachment(t, zs.view, S);
      const VkRenderingInfo info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &color_att,
         .pDepthAttachment = &z_att,
         .pStencilAttachment = &s_att,
      };
      PROC(CmdBeginRendering)(cb, &info);
      streams[i] = draw(cmd, t);
      if (i == 0)
         drops = cmd->state.gfx.render.zls_precise;
      PROC(CmdEndRendering)(cb);
      if (i == 0)
         processed = streams[0]->cr.process_empty_tiles;
   }
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(streams[0] != streams[1] && recorded(cmd, streams[0]));
   CHECK(processed);

   agx_unpack(NULL, &streams[0]->cr.zls_control, ZLS_CONTROL, control);
   const bool empty = streams[0]->cr.process_empty_tiles;
   const bool if_split = streams[0]->cr.split_empty_tiles;
   const bool ok = control.z_store == !(drops && (again & Z)) &&
                   control.s_store == !(drops && (again & S)) &&
                   empty == !(drops && again == ZS) && if_split;
   printf("%s %ux %s%s cleared again, first pass: empty tiles %s%s%s\n",
          agx_chip_name(dev->dev.chip), samples, again & Z ? "depth" : "",
          again == ZS  ? " and stencil"
          : again == S ? "stencil"
                       : "",
          empty ? "processed" : "skipped",
          if_split ? ", hardware split keeps clears" : "",
          ok ? "" : "   WRONG");
   failures += !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   destroy_target(&color);
   destroy_target(&zs);
}

/* On chips with the uncovered-tile wide-MSAA defect, a full-area pass-start
 * clear draw on a resident tilebuffer should stay OPAQUE for ISP HSR (skipping
 * the redundant background clear and allowing subsequent opaque draws to cull
 * the clear), while sub-rect clears, mid-pass vkCmdClearAttachments, and
 * mixed LOAD_OP_CLEAR + LOAD_OP_LOAD passes must stay TRANSLUCENT. */
static void
check_wide_ms_clear_hsr(VkCommandPool pool)
{
   const enum agx_chip chip = dev->dev.chip;
   if (!agx_chip_uncovered_tile_ms_defect(chip))
      return;

   /* Case 1: 4x MSAA 5-MRT deferred layout (24 B/sample, all LOAD_OP_CLEAR,
    * full render area) -> pass-start clear draw stays OPAQUE. */
   {
      const VkFormat fmts[5] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R32_SFLOAT,
         VK_FORMAT_R8G8B8A8_UNORM,
      };
      struct target targets[5];
      VkRenderingAttachmentInfo atts[5];
      for (unsigned i = 0; i < 5; ++i) {
         targets[i] = create_target(fmts[i], VK_SAMPLE_COUNT_4_BIT, 1);
         atts[i] = (VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = targets[i].view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = i == 4 ? VK_ATTACHMENT_STORE_OP_STORE
                              : VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .clearValue.color.float32 = {0.0f, 0.0f, 0.0f, 0.0f},
         };
      }
      const VkRenderingInfo info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 5,
         .pColorAttachments = atts,
      };

      VkCommandBuffer cb = begin_command_buffer(pool);
      struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
      PROC(CmdBeginRendering)(cb, &info);
      struct hk_cs *cs = cmd->current_cs.gfx;
      CHECK(cs && cs->stats.cmds != 0);
      const bool full_opaque =
         cs->vdm_has_non_translucent && cs->opaque_color_written == 0x1f;
      printf("%s 4x wide-MSAA full-area clear: non_translucent=%u opq=0x%x%s\n",
             agx_chip_name(chip), cs->vdm_has_non_translucent,
             cs->opaque_color_written, full_opaque ? "" : "   WRONG");
      failures += !full_opaque;

      /* Contrasting mid-pass vkCmdClearAttachments must flush as TRANSLUCENT. */
      const VkClearAttachment mid_att = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 0,
         .clearValue.color.float32 = {1.0f, 0.0f, 0.0f, 1.0f},
      };
      const VkClearRect mid_rect = {
         .rect = {{0, 0}, {SIZE, SIZE}},
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      PROC(CmdClearAttachments)(cb, 1, &mid_att, 1, &mid_rect);
      const bool mid_flushed = cs->opaque_color_written == 0;
      printf("%s 4x mid-pass CmdClearAttachments: opq=0x%x%s\n",
             agx_chip_name(chip), cs->opaque_color_written,
             mid_flushed ? "" : "   WRONG");
      failures += !mid_flushed;

      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);

      /* Contrasting sub-rect (incomplete_render_area) clear must stay
       * TRANSLUCENT so background reloads outside renderArea are preserved. */
      VkRenderingInfo sub_info = info;
      sub_info.renderArea = (VkRect2D){{0, 0}, {SIZE / 2, SIZE / 2}};
      cb = begin_command_buffer(pool);
      cmd = hk_cmd_buffer_from_handle(cb);
      PROC(CmdBeginRendering)(cb, &sub_info);
      cs = cmd->current_cs.gfx;
      CHECK(cs && cs->stats.cmds != 0);
      const bool sub_translucent =
         !cs->vdm_has_non_translucent && cs->opaque_color_written == 0;
      printf("%s 4x wide-MSAA sub-rect clear: non_translucent=%u opq=0x%x%s\n",
             agx_chip_name(chip), cs->vdm_has_non_translucent,
             cs->opaque_color_written, sub_translucent ? "" : "   WRONG");
      failures += !sub_translucent;

      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);

      for (unsigned i = 0; i < 5; ++i)
         destroy_target(&targets[i]);
   }

   /* Case 2: 2x MSAA mixed LOAD_OP_CLEAR (16 B) + LOAD_OP_LOAD (4 B) must stay
    * TRANSLUCENT so the loaded attachment is preserved in tile memory. */
   {
      struct target t0 =
         create_target(VK_FORMAT_R32G32B32A32_SFLOAT, VK_SAMPLE_COUNT_2_BIT, 1);
      struct target t1 =
         create_target(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_2_BIT, 1);
      VkRenderingAttachmentInfo atts[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = t0.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
         },
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = t1.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      const VkRenderingInfo info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = atts,
      };
      VkCommandBuffer cb = begin_command_buffer(pool);
      struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
      PROC(CmdBeginRendering)(cb, &info);
      struct hk_cs *cs = cmd->current_cs.gfx;
      CHECK(cs && cs->stats.cmds != 0);
      const bool mixed_translucent =
         !cs->vdm_has_non_translucent && cs->opaque_color_written == 0;
      printf("%s 2x mixed CLEAR+LOAD: non_translucent=%u opq=0x%x%s\n",
             agx_chip_name(chip), cs->vdm_has_non_translucent,
             cs->opaque_color_written, mixed_translucent ? "" : "   WRONG");
      failures += !mixed_translucent;
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      destroy_target(&t0);
      destroy_target(&t1);
   }
}

int
main(void)
{
   /* Keep what was printed if the driver crashes. */
   setvbuf(stdout, NULL, _IOLBF, 0);

   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(((PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance"))(
            &instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .dynamicRendering = VK_TRUE,
   };
   const char *const extension = VK_AMD_BUFFER_MARKER_EXTENSION_NAME;
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = &extension,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   VkCommandPool pool;
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   create_marker_buffer();
   const VkQueryPoolCreateInfo query_info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 1,
   };
   CHECK(PROC(CreateQueryPool)(device, &query_info, NULL, &query_pool) ==
         VK_SUCCESS);

   for (unsigned samples = 1; samples <= 4; samples *= 2) {
      for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
         context = tests[i].name;
         for (unsigned streams = 1; streams <= 3; ++streams) {
            check_pass(pool, &tests[i], samples, streams, false);
            check_pass(pool, &tests[i], samples, streams, true);
         }
      }

      for (unsigned i = 0; i < ARRAY_SIZE(colors_tests); ++i) {
         context = colors_tests[i].name;
         check_colors(pool, &colors_tests[i], samples, false);
         check_colors(pool, &colors_tests[i], samples, true);
      }

      context = "dropped store";
      check_dropped_store(pool, samples, ZS);
      check_dropped_store(pool, samples, Z);
      check_dropped_store(pool, samples, S);
   }

   context = "wide-ms clear HSR";
   check_wide_ms_clear_hsr(pool);

   context = "teardown";
   PROC(DestroyQueryPool)(device, query_pool, NULL);
   PROC(DestroyBuffer)(device, marker_buffer, NULL);
   PROC(FreeMemory)(device, marker_memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
