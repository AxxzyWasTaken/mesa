/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Which passes resolve in the tile, and that they process empty tiles (run
 * under the no-op DRM shim, one run per chip).
 *
 * An end-of-tile program writes whole tiles. A pass whose render area doesn't
 * cover its images has to resolve afterwards, or it writes pixels outside of
 * the area.
 *
 * Only the last end-of-tile program of a pass resolves in the tile. If the
 * hardware runs out of tiler heap during the pass, it stores the samples and
 * goes on (a partial render). Tiles without geometry after that are skipped
 * unless the pass processes empty tiles, and the resolve target keeps whatever
 * was in its memory there.
 *
 * Begin passes through the API and look at their control stream. Where the
 * driver resolves in the tile it has to process empty tiles, whatever the load
 * op is and also where it clears with a draw. Other passes must still skip
 * them, unless the background program or the depth hardware clears there. If
 * the pass clears with a draw, that already covers every tile.
 *
 * What the tile doesn't resolve has to be resolved by streams that the end of
 * the pass adds, once, also if the pass was suspended or its stream is closed
 * already. In the last case the pass needs another stream to resolve in the
 * tile as well. If the pass began in an earlier command buffer, the streams
 * have to wait for it: nothing else does if nothing is drawn after it resumes.
 *
 * The driver can continue the stream of the pass before. If only that one
 * stores a colour, the end of the merged pass has to store it, and AGX3 can't
 * resolve another colour in the tile then.
 *
 * A vkCmdResolveImage after the pass can become a resolve in the tile as well.
 * Then the pass has to process empty tiles even if its depth store is dropped
 * later, because a clear overwrites the depth image before anything reads it.
 *
 * Depth and stencil always resolve after the pass, which must not change how
 * its colours resolve. The pass has to store the samples for that, but only of
 * what is resolved, and only if memory doesn't have them already.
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

/* One colour of 4 bytes a sample, or two of 8: more than what G15 to G17P keep
 * in a tile that nothing covers, so they clear those with a draw. */
#define NARROW VK_FORMAT_R8G8B8A8_UNORM
#define WIDE   VK_FORMAT_R16G16B16A16_SFLOAT
#define UINT   VK_FORMAT_R8G8B8A8_UINT

/* At 4x eight colours of 16 bytes a sample fit in no chip's tile. */
#define HUGE_COLOR VK_FORMAT_R32G32B32A32_SFLOAT
#define MAX_COLORS 8

#define Z  VK_IMAGE_ASPECT_DEPTH_BIT
#define S  VK_IMAGE_ASPECT_STENCIL_BIT
#define ZS (Z | S)

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static struct target
create_target(VkFormat format, VkSampleCountFlagBits samples, unsigned size,
              unsigned layers, VkImageUsageFlags usage)
{
   struct target t;
   const VkImageAspectFlags aspects = vk_format_aspects(format);
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {size, size, 1},
      .mipLevels = 1,
      .arrayLayers = layers,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage | (aspects & ZS
                           ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                           : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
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

/* The render area covers all images, a part of them, or all of the multisample
 * images but not the larger resolve images (of the colours, or of depth and
 * stencil). */
enum area { WHOLE, PART, LARGER_RESOLVE, LARGER_ZS_RESOLVE };

/* A pass in one piece, one whose stream is closed when it ends (as a barrier
 * does), one suspended and resumed in the same command buffer or in the next
 * one, there without a stream or with one that stays empty. */
enum how { PLAIN, CLOSED, RESUMED, RESUMED_IN_NEXT, RESUMED_EMPTY };

/* What the command buffer did with the same images before: nothing, or a pass
 * with another part of them or all of them as its render area. */
enum before { NOTHING, OTHER_PART, ALL };

#define LOAD   VK_ATTACHMENT_LOAD_OP_LOAD
#define CLEAR  VK_ATTACHMENT_LOAD_OP_CLEAR
#define ANY    VK_ATTACHMENT_LOAD_OP_DONT_CARE
#define KEEP   VK_ATTACHMENT_LOAD_OP_NONE
#define STORE  VK_ATTACHMENT_STORE_OP_STORE
#define DROP   VK_ATTACHMENT_STORE_OP_DONT_CARE
#define ZERO   VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
#define LEAST  VK_RESOLVE_MODE_MIN_BIT
#define MOST   VK_RESOLVE_MODE_MAX_BIT

static const struct test {
   const char *name;
   VkFormat format;
   unsigned colors;
   VkAttachmentLoadOp load;
   VkAttachmentStoreOp store;
   bool resolve;
   enum area area;
   enum how how;
   unsigned layers; /* 0 for one */
   uint32_t view_mask;
   VkImageAspectFlags zs;         /* resolved as well */
   VkResolveModeFlagBits zs_mode; /* or, if none, cleared and stored */
   uint32_t keep; /* Colours that are loaded and stored, not resolved. */
   bool drawn;    /* Pretend that a draw wrote the first colour. */
   enum before before;
} tests[] = {
   {"narrow, any, resolve", NARROW, 1, ANY, DROP, true, WHOLE},
   {"narrow, any, store and resolve", NARROW, 1, ANY, STORE, true, WHOLE},
   {"narrow, clear, resolve", NARROW, 1, CLEAR, DROP, true, WHOLE},
   {"narrow, load, resolve", NARROW, 1, LOAD, DROP, true, WHOLE},
   {"wide, any, resolve", WIDE, 2, ANY, DROP, true, WHOLE},
   {"wide, clear, resolve", WIDE, 2, CLEAR, DROP, true, WHOLE},
   /* These resolve after the pass. */
   {"narrow, any, resolve, part", NARROW, 1, ANY, DROP, true, PART},
   {"narrow, any, both, part", NARROW, 1, ANY, STORE, true, PART},
   {"narrow, clear, resolve, part", NARROW, 1, CLEAR, DROP, true, PART},
   {"narrow, load, resolve, part", NARROW, 1, LOAD, DROP, true, PART},
   {"wide, any, resolve, part", WIDE, 2, ANY, DROP, true, PART},
   {"wide, clear, resolve, part", WIDE, 2, CLEAR, DROP, true, PART},
   {"narrow, any, larger resolve", NARROW, 1, ANY, DROP, true, LARGER_RESOLVE},
   {"wide, any, larger resolve", WIDE, 2, ANY, DROP, true, LARGER_RESOLVE},
   /* Nothing resolves: visiting tiles without geometry would only cost. */
   {"narrow, any, store", NARROW, 1, ANY, STORE, false, WHOLE},
   {"narrow, load, store", NARROW, 1, LOAD, STORE, false, WHOLE},
   {"wide, any, store", WIDE, 2, ANY, STORE, false, WHOLE},
   /* Neither do these, but they clear. Where a draw clears the colours, every
    * tile has geometry, and the depth hardware clears there too. */
   {"narrow, clear, store", NARROW, 1, CLEAR, STORE, false, WHOLE},
   {"narrow, clear, store, part", NARROW, 1, CLEAR, STORE, false, PART},
   {"wide, clear, store", WIDE, 2, CLEAR, STORE, false, WHOLE},
   {"wide, clear, store, part", WIDE, 2, CLEAR, STORE, false, PART},
   {"narrow and depth, clear", NARROW, 1, CLEAR, STORE, false, WHOLE, .zs = Z},
   {"wide and depth, clear", WIDE, 2, CLEAR, STORE, false, WHOLE, .zs = Z},
   {"wide and stencil, clear", WIDE, 2, CLEAR, STORE, false, WHOLE, .zs = S},
   {"wide and both, clear", WIDE, 2, CLEAR, STORE, false, WHOLE, .zs = ZS},
   {"wide and depth, clear, part", WIDE, 2, CLEAR, STORE, false, PART, .zs = Z},
   {"wide, clear, resolve; depth, clear", WIDE, 2, CLEAR, DROP, true, WHOLE,
    .zs = Z},
   /* Only depth is cleared: nothing else covers the tiles. */
   {"wide, any; depth, clear", WIDE, 2, ANY, STORE, false, WHOLE, .zs = Z},
   {"wide, any; depth, clear, part", WIDE, 2, ANY, STORE, false, PART,
    .zs = Z},
   {"only depth, clear", NARROW, 0, ANY, DROP, false, WHOLE, .zs = Z},
   {"only depth, clear, part", NARROW, 0, ANY, DROP, false, PART, .zs = Z},
   /* Colours that don't fit in the tile are cleared with a draw, from M3 on. */
   {"huge, clear, store", HUGE_COLOR, 8, CLEAR, STORE, false, WHOLE},
   {"huge and depth, clear", HUGE_COLOR, 8, CLEAR, STORE, false, WHOLE,
    .zs = Z},
   {"huge and both, clear", HUGE_COLOR, 8, CLEAR, STORE, false, WHOLE,
    .zs = ZS},
   {"huge and depth, clear, part", HUGE_COLOR, 8, CLEAR, STORE, false, PART,
    .zs = Z},
   {"huge, any; depth, clear", HUGE_COLOR, 8, ANY, STORE, false, WHOLE,
    .zs = Z},
   /* Who resolves, however the pass ends. */
   {"closed", NARROW, 1, LOAD, DROP, true, WHOLE, CLOSED},
   {"closed, wide", WIDE, 2, LOAD, DROP, true, WHOLE, CLOSED},
   {"closed, part", NARROW, 1, ANY, DROP, true, PART, CLOSED},
   {"closed, wide, part", WIDE, 2, ANY, DROP, true, PART, CLOSED},
   {"resumed", NARROW, 1, ANY, DROP, true, WHOLE, RESUMED},
   {"resumed, part", NARROW, 1, ANY, DROP, true, PART, RESUMED},
   {"resumed in next", NARROW, 1, ANY, DROP, true, WHOLE, RESUMED_IN_NEXT},
   {"resumed in next, part", NARROW, 1, ANY, DROP, true, PART, RESUMED_IN_NEXT},
   {"resumed empty", NARROW, 1, ANY, DROP, true, WHOLE, RESUMED_EMPTY},
   {"resumed empty, wide", WIDE, 2, ANY, DROP, true, WHOLE, RESUMED_EMPTY},
   {"two layers", NARROW, 1, ANY, DROP, true, WHOLE, PLAIN, 2},
   {"two layers, part", NARROW, 1, ANY, DROP, true, PART, PLAIN, 2},
   {"both views", NARROW, 1, ANY, DROP, true, WHOLE, PLAIN, 2, 3},
   {"second view only", NARROW, 1, ANY, DROP, true, WHOLE, PLAIN, 2, 2},
   {"integer", UINT, 1, ANY, DROP, true, WHOLE},
   {"integer, part", UINT, 1, ANY, DROP, true, PART},
   {"depth", NARROW, 1, ANY, DROP, true, WHOLE, PLAIN, 1, 0, Z, ZERO},
   {"depth, part", NARROW, 1, ANY, DROP, true, PART, PLAIN, 1, 0, Z, ZERO},
   {"depth max", NARROW, 1, ANY, DROP, true, WHOLE, PLAIN, 1, 0, Z, MOST},
   {"depth max, part", NARROW, 1, ANY, DROP, true, PART, PLAIN, 1, 0, Z, MOST},
   {"stencil", NARROW, 1, ANY, DROP, true, WHOLE, PLAIN, 1, 0, S, ZERO},
   {"stencil, part", NARROW, 1, ANY, DROP, true, PART, PLAIN, 1, 0, S, ZERO},
   {"stencil min", NARROW, 1, ANY, DROP, true, WHOLE, PLAIN, 1, 0, S, LEAST},
   {"stencil min, part", NARROW, 1, ANY, DROP, true, PART, PLAIN, 1, 0, S,
    LEAST},
   {"both", NARROW, 1, ANY, DROP, true, WHOLE, PLAIN, 1, 0, ZS, LEAST},
   {"both, part", NARROW, 1, ANY, DROP, true, PART, PLAIN, 1, 0, ZS, LEAST},
   {"both, resumed in next", NARROW, 1, ANY, DROP, true, WHOLE, RESUMED_IN_NEXT,
    1, 0, ZS, LEAST},
   {"depth, stored colour", NARROW, 1, ANY, STORE, true, WHOLE, PLAIN, 1, 0, Z,
    ZERO},
   {"depth, cleared colour", NARROW, 1, CLEAR, DROP, true, WHOLE, PLAIN, 1, 0,
    Z, ZERO},
   {"depth, wide", WIDE, 2, ANY, DROP, true, WHOLE, PLAIN, 1, 0, Z, ZERO},
   {"depth, wide, part", WIDE, 2, ANY, DROP, true, PART, PLAIN, 1, 0, Z, ZERO},
   {"depth, closed", NARROW, 1, LOAD, DROP, true, WHOLE, CLOSED, 1, 0, Z, ZERO},
   {"depth, two layers", NARROW, 1, ANY, DROP, true, WHOLE, PLAIN, 2, 0, Z,
    ZERO},
   {"depth, no colour resolve", NARROW, 1, ANY, STORE, false, WHOLE, PLAIN, 1,
    0, Z, ZERO},
   {"depth, larger", NARROW, 1, ANY, DROP, true, LARGER_ZS_RESOLVE, PLAIN, 1, 0,
    Z, ZERO},
   {"stencil, larger", NARROW, 1, ANY, DROP, true, LARGER_ZS_RESOLVE, PLAIN, 1,
    0, S, ZERO},
   {"both, larger", NARROW, 1, CLEAR, DROP, true, LARGER_ZS_RESOLVE, PLAIN, 1,
    0, ZS, MOST},
   {"both, wide, larger", WIDE, 2, ANY, DROP, true, LARGER_ZS_RESOLVE, PLAIN, 1,
    0, ZS, MOST},
   /* AGX3 can't resolve one colour in the tile and store another. The other one
    * is never written, so up to G17P the end of the pass drops it from the
    * programs. That must not change who resolves the first one. */
   {"narrow, one kept", NARROW, 2, ANY, DROP, true, WHOLE, .keep = 2},
   {"narrow, first kept", NARROW, 2, ANY, DROP, true, WHOLE, .keep = 1},
   {"narrow, one kept, drawn", NARROW, 2, LOAD, DROP, true, WHOLE, .keep = 2,
    .drawn = true},
   {"wide, one kept", WIDE, 2, ANY, DROP, true, WHOLE, .keep = 2},
   {"closed, one kept", NARROW, 2, LOAD, DROP, true, WHOLE, CLOSED, .keep = 2},
   /* Tile programs are cached for the command buffer. */
   {"part after other part", NARROW, 1, ANY, DROP, true, PART,
    .before = OTHER_PART},
   {"part after all", NARROW, 1, ANY, DROP, true, PART, .before = ALL},
   {"wide, part after other part", WIDE, 2, ANY, DROP, true, PART,
    .before = OTHER_PART},
   {"wide, part after all", WIDE, 2, ANY, DROP, true, PART, .before = ALL},
};

/* Whether both halves of a render wait for all graphics work of earlier command
 * buffers, which may be a compute clear. */
static bool
waits_on_earlier(const struct hk_cs *cs)
{
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (!(cs->sync.dep[sq].prior & HK_SYNC_GFX) ||
          !(cs->sync.dep_ta[sq].prior & HK_SYNC_GFX))
         return false;
   }
   return true;
}

/* End the pass and return how many streams that adds, and how many of them wait
 * for earlier command buffers. A pass without draws may lose its own stream at
 * the same time. */
static unsigned
end_rendering(VkCommandBuffer cb, unsigned *waiting)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const uint32_t last = cmd->sync.next_seq;
   PROC(CmdEndRendering)(cb);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   unsigned added = 0;
   *waiting = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->sync.seq > last) {
         added++;
         *waiting += waits_on_earlier(cs);
      }
   }
   return added;
}

/* Whether the stream that resolves in the tile processes empty tiles: the one
 * that was open before the pass ended, or if there was none, the first one that
 * the end added (after stream number last). The end of the pass may have dropped
 * the former. Renders that resolve what is left come after the latter. */
static bool
processes_empty_tiles(const struct hk_cmd_buffer *cmd, const struct hk_cs *open,
                      uint32_t last)
{
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (open ? cs == open : cs->sync.seq > last)
         return cs->cr.process_empty_tiles;
   }
   return false;
}

static bool
resolves_in_tile(const struct hk_cmd_buffer *cmd)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   return render->g17p_direct_color_resolve || render->agx2_resolve_mask;
}

static VkCommandBuffer
begin_commands(VkCommandPool pool)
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

static bool
check_pass(VkCommandPool pool, const struct test *t,
           VkSampleCountFlagBits samples)
{
   const enum agx_chip chip = dev->dev.chip;
   const unsigned layers = MAX2(t->layers, 1);
   const unsigned resolved = t->colors - util_bitcount(t->keep);
   struct target ms[MAX_COLORS], one[MAX_COLORS], zs[2];
   VkRenderingAttachmentInfo att[MAX_COLORS], zs_att;
   for (unsigned i = 0; i < t->colors; ++i) {
      const bool keep = t->keep & BITFIELD_BIT(i);
      const bool resolve = t->resolve && !keep;
      ms[i] = create_target(t->format, samples, SIZE, layers, 0);
      one[i] = create_target(t->format, VK_SAMPLE_COUNT_1_BIT,
                             t->area == LARGER_RESOLVE ? 2 * SIZE : SIZE,
                             layers, 0);
      att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ms[i].view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .resolveMode = !resolve            ? VK_RESOLVE_MODE_NONE
                        : t->format == UINT ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                                            : VK_RESOLVE_MODE_AVERAGE_BIT,
         .resolveImageView = resolve ? one[i].view : VK_NULL_HANDLE,
         .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = keep ? LOAD : t->load,
         .storeOp = keep ? STORE : t->store,
         .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
      };
   }

   if (t->zs) {
      const VkFormat format = t->zs == Z   ? VK_FORMAT_D32_SFLOAT
                              : t->zs == S ? VK_FORMAT_S8_UINT
                                           : VK_FORMAT_D32_SFLOAT_S8_UINT;
      zs[0] = create_target(format, samples, SIZE, layers, 0);
      zs[1] = create_target(format, VK_SAMPLE_COUNT_1_BIT,
                            t->area == LARGER_ZS_RESOLVE ? 2 * SIZE : SIZE,
                            layers, 0);
      zs_att = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = zs[0].view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .resolveMode = t->zs_mode,
         .resolveImageView = t->zs_mode ? zs[1].view : VK_NULL_HANDLE,
         .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = t->zs_mode ? ANY : CLEAR,
         .storeOp = t->zs_mode ? DROP : STORE,
         .clearValue.depthStencil = {0.5f, 7},
      };
   }

   VkCommandBuffer cb = begin_commands(pool), first = VK_NULL_HANDLE;
   VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = t->area == PART
                       ? (VkRect2D){{40, 24}, {SIZE / 2, SIZE / 2}}
                       : (VkRect2D){{0, 0}, {SIZE, SIZE}},
      .layerCount = layers,
      .viewMask = t->view_mask,
      .colorAttachmentCount = t->colors,
      .pColorAttachments = att,
      .pDepthAttachment = t->zs & Z ? &zs_att : NULL,
      .pStencilAttachment = t->zs & S ? &zs_att : NULL,
   };
   bool once = true;
   unsigned waiting;
   if (t->how >= RESUMED) {
      info.flags = VK_RENDERING_SUSPENDING_BIT;
      PROC(CmdBeginRendering)(cb, &info);
      once = end_rendering(cb, &waiting) == 0;
      if (t->how != RESUMED) {
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         first = cb;
         cb = begin_commands(pool);
      }
      info.flags = VK_RENDERING_RESUMING_BIT;
   }
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   if (t->before != NOTHING) {
      VkRenderingInfo other = info;
      other.renderArea = t->before == ALL
                            ? (VkRect2D){{0, 0}, {SIZE, SIZE}}
                            : (VkRect2D){{136, 120}, {SIZE / 4, SIZE / 4}};
      PROC(CmdBeginRendering)(cb, &other);
      const bool other_in_tile = resolves_in_tile(cmd);
      once = end_rendering(cb, &waiting) == (other_in_tile ? 0 : resolved) &&
             (t->before == ALL || !other_in_tile);
   }
   PROC(CmdBeginRendering)(cb, &info);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   const bool in_tile = resolves_in_tile(cmd);
   /* A resumed pass opens its stream with the first draw. */
   CHECK(cmd->current_cs.gfx || info.flags);
   const bool empty =
      cmd->current_cs.gfx && cmd->current_cs.gfx->cr.process_empty_tiles;
   const bool spills =
      agx_tilebuffer_spills(&cmd->state.gfx.render.tilebuffer);
   CHECK(spills || t->format != HUGE_COLOR || samples < 4);

   if (t->how == CLOSED)
      hk_cmd_buffer_end_graphics(cmd);
   else if (t->how == RESUMED_EMPTY)
      CHECK(hk_cmd_buffer_get_cs(cmd, false));
   const struct hk_cs *open = cmd->current_cs.gfx;
   if (t->drawn) {
      cmd->current_cs.gfx->stats.cmds = 1;
      cmd->state.gfx.render.color_written = 1;
   }
   const uint32_t last = cmd->sync.next_seq;
   const unsigned resolves = end_rendering(cb, &waiting);
   const bool empty_at_end = processes_empty_tiles(cmd, open, last);

   /* AGX2 asks for empty tiles in a pass that clears, also where a smaller
    * render area makes it clear with a draw. The others don't then, nor where
    * they clear wide colours or colours outside of the tile with one. */
   const bool clears = t->load == CLEAR || (t->zs && !t->zs_mode);
   const bool whole = t->area == WHOLE || t->area == LARGER_ZS_RESOLVE;
   const bool clear_draw =
      !whole ||
      (t->load == CLEAR &&
       (spills || ((t->format == WIDE || t->format == HUGE_COLOR) &&
                   agx_chip_uncovered_tile_ms_defect(chip))));
   const bool want =
      in_tile || (clears && (!clear_draw || !agx_chip_agx3_path(chip)));
   const bool may = t->resolve && whole && t->format != UINT &&
                    (!t->view_mask || t->view_mask == BITFIELD_MASK(layers)) &&
                    !info.flags && !(t->keep && agx_chip_agx3_path(chip));
   /* One render for each image and view. AGX2 resolves depth and stencil of
    * one image separately, and it replaces a pass that only clears with an
    * image clear. */
   const unsigned views = t->view_mask ? util_bitcount(t->view_mask) : 1;
   const bool image_clear =
      clears && whole && !in_tile && !agx_chip_agx3_path(chip);
   const unsigned zs_later = !t->zs_mode                             ? 0
                             : t->zs == ZS && agx_chip_is_agx2(chip) ? 2
                                                                     : 1;
   const unsigned later = (t->resolve && !in_tile ? resolved * views : 0) +
                          zs_later + image_clear +
                          (in_tile && t->how == CLOSED);
   const bool waits = !first || waiting == resolves;
   const bool ok = (may || !in_tile) && once && resolves == later && waits &&
                   (empty == want || info.flags) &&
                   (empty_at_end || !in_tile);
   printf("%s %ux %-34s resolves %s, %u streams after it%s, empty tiles %s%s\n",
          agx_chip_name(chip), samples, t->name,
          in_tile ? "in the tile" : "not in the tile", resolves,
          waits ? "" : " that don't wait", empty ? "processed" : "skipped",
          ok ? "" : "   WRONG");
   failures += !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   if (first)
      PROC(FreeCommandBuffers)(device, pool, 1, &first);
   if (t->zs) {
      destroy_target(&zs[0]);
      destroy_target(&zs[1]);
   }
   for (unsigned i = 0; i < t->colors; ++i) {
      destroy_target(&ms[i]);
      destroy_target(&one[i]);
   }
   return in_tile;
}

/* What the draws of a pass do with depth and stencil. */
enum use { NOT_USED, TESTED, WRITTEN };

static void
pretend_draw(struct hk_cmd_buffer *cmd, enum use use)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   CHECK(cmd->current_cs.gfx);
   cmd->current_cs.gfx->stats.cmds = 1;
   render->color_written = 1;
   render->g17p_zls_touched |= use == NOT_USED ? 0 : ZS;
   render->g17p_zls_written |= use == WRITTEN ? ZS : 0;
}

/* Which of depth and stencil a pass loads and stores if it resolves some of
 * them and drops the samples. The resolve reads them from memory, so the pass
 * has to store what it changed or cleared, but not what it only loaded: that is
 * in memory already. A plane that no draw used isn't loaded either then.
 *
 * The pass can be suspended, and resumed in the next command buffer. Then the
 * first part doesn't store what it only loaded either, and the second part
 * loads whatever the first one had. */
static void
check_zs_traffic(VkCommandPool pool, VkSampleCountFlagBits samples,
                 VkAttachmentLoadOp load, VkImageAspectFlags resolved,
                 enum use use, bool resumed)
{
   const VkFormat format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   struct target ms = create_target(NARROW, samples, SIZE, 1, 0);
   struct target zs = create_target(format, samples, SIZE, 1, 0);
   struct target one = create_target(format, VK_SAMPLE_COUNT_1_BIT, SIZE, 1, 0);
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = ms.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = ANY,
      .storeOp = STORE,
   };
   VkRenderingAttachmentInfo att[2];
   for (unsigned i = 0; i < 2; ++i) {
      const bool resolve = resolved & (i ? S : Z);
      att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = zs.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .resolveMode = resolve ? ZERO : VK_RESOLVE_MODE_NONE,
         .resolveImageView = resolve ? one.view : VK_NULL_HANDLE,
         .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = load,
         .storeOp = load == KEEP ? VK_ATTACHMENT_STORE_OP_NONE : DROP,
         .clearValue.depthStencil = {0.5f, 7},
      };
   }
   VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = resumed ? VK_RENDERING_SUSPENDING_BIT : 0,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
      .pDepthAttachment = &att[0],
      .pStencilAttachment = &att[1],
   };

   for (unsigned part = 0; part <= resumed; ++part) {
      const bool last = part == resumed;
      if (part)
         info.flags = VK_RENDERING_RESUMING_BIT;
      VkCommandBuffer cb = begin_commands(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      PROC(CmdBeginRendering)(cb, &info);
      CHECK(hk_cmd_buffer_get_cs(cmd, false));
      const bool precise = cmd->state.gfx.render.zls_precise;
      struct hk_cs *cs = cmd->current_cs.gfx;
      pretend_draw(cmd, use);
      unsigned waiting;
      const unsigned resolves = end_rendering(cb, &waiting);
      bool ok = !last ? !resolves
                      : resolves == (resolved == ZS &&
                                           agx_chip_is_agx2(dev->dev.chip)
                                        ? 2
                                        : 1);

      agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
      const bool loaded = part || load == LOAD || load == KEEP;
      for (unsigned i = 0; i < 2; ++i) {
         const bool resolve = resolved & (i ? S : Z);
         const bool has_load = i ? zls.s_load : zls.z_load;
         const bool has_store = i ? zls.s_store : zls.z_store;
         const bool has_plane =
            i ? cs->cr.stencil.buffer != 0 : cs->cr.depth.buffer != 0;
         /* Memory still has what the tile has at the end, or no one reads it
          * later. A part of a pass can't tell the latter. Nor does it look for
          * the former if the application doesn't ask for a load. */
         const bool unchanged = resumed ? part || load == LOAD
                                        : loaded || (!resolve && load == ANY);
         const bool drops_clear = !resumed && load == CLEAR && !resolve;
         const bool plane = use != NOT_USED || !(unchanged || drops_clear);
         const bool store = use == WRITTEN || !unchanged
                               ? resolve || !precise || !last
                               : false;
         ok &= has_plane == plane && has_load == (plane && loaded) &&
               has_store == (plane && store);
      }
      printf("%s %ux %s%s, resolves%s%s, %s:%s%s%s%s%s%s\n",
             agx_chip_name(dev->dev.chip), samples,
             load == LOAD    ? "load"
             : load == CLEAR ? "clear"
             : load == KEEP  ? "none"
                             : "any",
             !resumed ? ""
             : part   ? ", resumed"
                      : ", suspended",
             resolved & Z ? " depth" : "", resolved & S ? " stencil" : "",
             use == NOT_USED   ? "unused"
             : use == TESTED ? "tested"
                             : "written",
             zls.z_load ? " loads depth" : "",
             zls.z_store ? " stores depth" : "",
             zls.s_load ? " loads stencil" : "",
             zls.s_store ? " stores stencil" : "",
             zls.z_load || zls.z_store || zls.s_load || zls.s_store
                ? ""
                : " no traffic",
             ok ? "" : "   WRONG");
      failures += !ok;
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   destroy_target(&ms);
   destroy_target(&zs);
   destroy_target(&one);
}

/* The same pass as a VkRenderPass, with or without a resolve of depth and
 * stencil. Returns whether the colour resolves in the tile. */
static bool
check_render_pass(VkCommandPool pool, VkSampleCountFlagBits samples,
                  VkImageAspectFlags resolved, unsigned zs_size)
{
   const VkFormat zs_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   struct target t[] = {
      create_target(NARROW, samples, SIZE, 1, 0),
      create_target(zs_format, samples, SIZE, 1, 0),
      create_target(NARROW, VK_SAMPLE_COUNT_1_BIT, SIZE, 1, 0),
      create_target(zs_format, VK_SAMPLE_COUNT_1_BIT, zs_size, 1, 0),
   };
   const unsigned count = resolved ? 4 : 3;
   VkAttachmentDescription2 desc[4];
   VkAttachmentReference2 ref[4];
   VkImageView views[4];
   for (unsigned i = 0; i < 4; ++i) {
      const bool ms = i < 2, is_zs = i & 1;
      desc[i] = (VkAttachmentDescription2){
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = is_zs ? zs_format : NARROW,
         .samples = ms ? samples : VK_SAMPLE_COUNT_1_BIT,
         .loadOp = ms ? CLEAR : ANY,
         .storeOp = ms ? DROP : STORE,
         .stencilLoadOp = ms ? CLEAR : ANY,
         .stencilStoreOp = ms ? DROP : STORE,
         .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
         .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      ref[i] = (VkAttachmentReference2){
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
         .attachment = i,
         .layout = VK_IMAGE_LAYOUT_GENERAL,
         .aspectMask = is_zs ? ZS : VK_IMAGE_ASPECT_COLOR_BIT,
      };
      views[i] = t[i].view;
   }
   const VkSubpassDescriptionDepthStencilResolve zs_resolve = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE,
      .depthResolveMode = resolved & Z ? ZERO : VK_RESOLVE_MODE_NONE,
      .stencilResolveMode = resolved & S ? ZERO : VK_RESOLVE_MODE_NONE,
      .pDepthStencilResolveAttachment = &ref[3],
   };
   const VkSubpassDescription2 subpass = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
      .pNext = resolved ? &zs_resolve : NULL,
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ref[0],
      .pResolveAttachments = &ref[2],
      .pDepthStencilAttachment = &ref[1],
   };
   const VkRenderPassCreateInfo2 pass_info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
      .attachmentCount = count,
      .pAttachments = desc,
      .subpassCount = 1,
      .pSubpasses = &subpass,
   };
   VkRenderPass pass;
   CHECK(PROC(CreateRenderPass2)(device, &pass_info, NULL, &pass) ==
         VK_SUCCESS);
   const VkFramebufferCreateInfo fb_info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = pass,
      .attachmentCount = count,
      .pAttachments = views,
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(PROC(CreateFramebuffer)(device, &fb_info, NULL, &fb) == VK_SUCCESS);

   VkCommandBuffer cb = begin_commands(pool);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const VkClearValue clear[4] = {
      {.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f}},
      {.depthStencil = {0.5f, 7}},
   };
   const VkRenderPassBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = pass,
      .framebuffer = fb,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .clearValueCount = 2,
      .pClearValues = clear,
   };
   PROC(CmdBeginRenderPass)(cb, &begin, VK_SUBPASS_CONTENTS_INLINE);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   const bool in_tile = resolves_in_tile(cmd);
   const bool precise = cmd->state.gfx.render.zls_precise;
   struct hk_cs *cs = cmd->current_cs.gfx;
   pretend_draw(cmd, WRITTEN);
   const uint32_t last = cmd->sync.next_seq;
   PROC(CmdEndRenderPass)(cb);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   unsigned resolves = 0;
   list_for_each_entry(struct hk_cs, other, &cmd->control_streams, node)
      resolves += other->sync.seq > last;

   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
   const unsigned zs_later =
      !resolved                                           ? 0
      : resolved == ZS && agx_chip_is_agx2(dev->dev.chip) ? 2
                                                          : 1;
   const bool ok = resolves == zs_later + !in_tile &&
                   zls.z_store == (!precise || (resolved & Z)) &&
                   zls.s_store == (!precise || (resolved & S));
   printf("%s %ux render pass, resolves%s%s%s: colour %s, %u streams after "
          "it%s%s%s\n",
          agx_chip_name(dev->dev.chip), samples, resolved & Z ? " depth" : "",
          resolved & S ? " stencil" : "",
          !resolved        ? " only colour"
          : zs_size > SIZE ? " to a larger image"
                           : "",
          in_tile ? "in the tile" : "not in the tile", resolves,
          zls.z_store ? ", stores depth" : "",
          zls.s_store ? ", stores stencil" : "", ok ? "" : "   WRONG");
   failures += !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   PROC(DestroyFramebuffer)(device, fb, NULL);
   PROC(DestroyRenderPass)(device, pass, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      destroy_target(&t[i]);
   return in_tile;
}

/* Whether vkCmdResolveImage after a pass becomes a part of it, and that the
 * pass then processes empty tiles. It has to do so even if its depth store is
 * dropped because the next pass clears the depth image. */
static bool
check_resolve_after(VkCommandPool pool, VkSampleCountFlagBits samples,
                    VkAttachmentLoadOp load, bool resolve)
{
   struct target ms = create_target(NARROW, samples, SIZE, 1,
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
   struct target one = create_target(NARROW, VK_SAMPLE_COUNT_1_BIT, SIZE, 1,
                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT);
   struct target z = create_target(VK_FORMAT_D32_SFLOAT, samples, SIZE, 1, 0);
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = ms.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = load,
      .storeOp = STORE,
   };
   const VkRenderingAttachmentInfo depth = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = z.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = CLEAR,
      .storeOp = STORE,
      .clearValue.depthStencil = {0.5f, 0},
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
      .pDepthAttachment = &depth,
   };

   VkCommandBuffer cb = begin_commands(pool);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   PROC(CmdBeginRendering)(cb, &info);
   struct hk_cs *cs = cmd->current_cs.gfx;
   CHECK(cs && !resolves_in_tile(cmd));
   cs->stats.cmds = 1;
   cmd->state.gfx.render.color_written = 1;
   unsigned waiting;
   CHECK(end_rendering(cb, &waiting) == 0);

   const uint32_t last = cmd->sync.next_seq;
   const uint64_t store_only = cs->cr.eot.main.usc;
   if (resolve) {
      const VkImageResolve region = {
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .extent = {SIZE, SIZE, 1},
      };
      PROC(CmdResolveImage)(cb, ms.image, VK_IMAGE_LAYOUT_GENERAL, one.image,
                            VK_IMAGE_LAYOUT_GENERAL, 1, &region);
   }
   const bool folded =
      cmd->sync.next_seq == last && cs->cr.eot.main.usc != store_only;
   const bool droppable = cmd->state.pending_z_store.cs == cs;
   const bool empty = cs->cr.process_empty_tiles;

   PROC(CmdBeginRendering)(cb, &info);
   end_rendering(cb, &waiting);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
   const bool dropped = droppable && !zls.z_store;
   const bool empty_at_end = cs->cr.process_empty_tiles;

   /* The clear needs empty tiles as long as its result is stored. */
   const bool ok = empty && dropped == droppable &&
                   empty_at_end == (folded || load == CLEAR || !dropped);
   printf("%s %ux %s, %s: %s, depth store %s, empty tiles %s%s\n",
          agx_chip_name(dev->dev.chip), samples,
          load == LOAD    ? "load"
          : load == CLEAR ? "clear"
                          : "any",
          resolve ? "resolve after the pass" : "no resolve",
          folded ? "resolves in the tile" : "not in the tile",
          dropped ? "dropped" : "kept", empty_at_end ? "processed" : "skipped",
          ok ? "" : "   WRONG");
   failures += !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   destroy_target(&ms);
   destroy_target(&one);
   destroy_target(&z);
   return folded && dropped;
}

/* A pass that draws two colours and stores them, then one that resolves the
 * first and drops its samples. The second pass stores the other colour as well
 * or doesn't have it. Returns whether the driver merged them. */
static bool
check_two_passes(VkCommandPool pool, VkSampleCountFlagBits samples, bool both)
{
   const enum agx_chip chip = dev->dev.chip;
   struct target ms[2];
   struct target one = create_target(NARROW, VK_SAMPLE_COUNT_1_BIT, SIZE, 1, 0);
   VkRenderingAttachmentInfo att[2];
   for (unsigned i = 0; i < 2; ++i) {
      ms[i] = create_target(NARROW, samples, SIZE, 1, 0);
      att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ms[i].view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = LOAD,
         .storeOp = STORE,
      };
   }
   VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 2,
      .pColorAttachments = att,
   };

   VkCommandBuffer cb = begin_commands(pool);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   PROC(CmdBeginRendering)(cb, &info);
   struct hk_cs *cs = cmd->current_cs.gfx;
   CHECK(cs && !resolves_in_tile(cmd));
   cs->stats.cmds = 1;
   cmd->state.gfx.render.color_written = 3;
   unsigned waiting;
   CHECK(end_rendering(cb, &waiting) == 0);

   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
   };
   PROC(CmdPipelineBarrier)(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 1,
                            &barrier, 0, NULL, 0, NULL);

   att[0].storeOp = DROP;
   att[0].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
   att[0].resolveImageView = one.view;
   att[0].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   info.colorAttachmentCount = both ? 2 : 1;
   PROC(CmdBeginRendering)(cb, &info);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   const bool merged = cmd->current_cs.gfx == cs;
   const bool in_tile = resolves_in_tile(cmd);
   CHECK(cmd->current_cs.gfx);
   const bool empty = cmd->current_cs.gfx->cr.process_empty_tiles;
   cmd->current_cs.gfx->stats.cmds++;
   cmd->state.gfx.render.color_written |= 1;
   const unsigned resolves = end_rendering(cb, &waiting);

   const bool may = !agx_chip_agx3_path(chip) || !(merged || both);
   const bool ok = resolves == !in_tile && (!in_tile || (may && empty));
   printf("%s %ux two passes, the second with %s: %s, resolves %s, %u streams "
          "after it%s\n",
          agx_chip_name(chip), samples, both ? "both colours" : "one colour",
          merged ? "merged" : "not merged",
          in_tile ? "in the tile" : "not in the tile", resolves,
          ok ? "" : "   WRONG");
   failures += !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   destroy_target(&ms[0]);
   destroy_target(&ms[1]);
   destroy_target(&one);
   return merged;
}

static VkBuffer
create_buffer_bound(VkDeviceSize size, VkBufferUsageFlags usage,
                    VkDeviceMemory mem, VkDeviceMemory *owned_mem)
{
   const VkBufferCreateInfo bi = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
   };
   VkBuffer buf;
   CHECK(PROC(CreateBuffer)(device, &bi, NULL, &buf) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buf, &req);
   if (mem == VK_NULL_HANDLE) {
      const VkMemoryAllocateInfo alloc = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
      };
      CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &mem) == VK_SUCCESS);
      *owned_mem = mem;
   } else if (owned_mem) {
      *owned_mem = VK_NULL_HANDLE;
   }
   CHECK(PROC(BindBufferMemory)(device, buf, mem, 0) == VK_SUCCESS);
   return buf;
}

/* Pending dead depth-store elision must survive disjoint buffer copies (both
 * queued via hk_copy_pending_flush and direct via hk_copy_buffer_now), fills,
 * updates, and buffer markers (both deferred transfer-only and immediate
 * non-transfer-only), while any buffer op aliasing the depth image memory must
 * keep the depth store intact. */
static bool
check_pending_z_store_across_buffer_ops(VkCommandPool pool)
{
   struct target color = create_target(NARROW, VK_SAMPLE_COUNT_1_BIT, SIZE, 1, 0);
   struct target z =
      create_target(VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT, SIZE, 1,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT);

   VkDeviceMemory src_mem = VK_NULL_HANDLE, dst_mem = VK_NULL_HANDLE,
                  xfer_mark_mem = VK_NULL_HANDLE, imm_mark_mem = VK_NULL_HANDLE;
   VkBuffer src_buf = create_buffer_bound(
      4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      VK_NULL_HANDLE, &src_mem);
   VkBuffer dst_buf = create_buffer_bound(
      4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      VK_NULL_HANDLE, &dst_mem);
   VkBuffer xfer_marker_buf = create_buffer_bound(
      256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_NULL_HANDLE, &xfer_mark_mem);
   VkBuffer imm_marker_buf = create_buffer_bound(
      256,
      VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      VK_NULL_HANDLE, &imm_mark_mem);
   VkBuffer alias_buf = create_buffer_bound(
      4096,
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      z.memory, NULL);

   enum op_kind {
      OP_QUEUED_COPY_TO_PASS,
      OP_QUEUED_COPY_TO_CLEAR,
      OP_DIRECT_COPY,
      OP_FILL,
      OP_UPDATE,
      OP_DEFERRED_MARKER_DRAINED,
      OP_IMMEDIATE_MARKER,
      OP_ALIAS_QUEUED_COPY,
      OP_ALIAS_DIRECT_COPY,
      OP_ALIAS_FILL,
      OP_ALIAS_UPDATE,
      OP_ALIAS_MARKER,
      OP_COUNT,
   };
   static const char *const op_names[OP_COUNT] = {
      "disjoint queued copy -> pass clear",
      "disjoint queued copy -> CmdClearDepthStencilImage",
      "disjoint direct multi-region copy",
      "disjoint CmdFillBuffer",
      "disjoint CmdUpdateBuffer",
      "disjoint deferred marker drained before pass",
      "disjoint immediate non-transfer-only marker",
      "aliasing queued copy",
      "aliasing direct multi-region copy",
      "aliasing CmdFillBuffer",
      "aliasing CmdUpdateBuffer",
      "aliasing immediate marker",
   };

   const VkRenderingAttachmentInfo c_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = color.view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = CLEAR,
      .storeOp = STORE,
   };
   const VkRenderingAttachmentInfo z_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = z.view,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .loadOp = CLEAR,
      .storeOp = STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &c_att,
      .pDepthAttachment = &z_att,
   };

   unsigned dropped_count = 0;
   for (unsigned op = 0; op < OP_COUNT; ++op) {
      VkCommandBuffer cb = begin_commands(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

      PROC(CmdBeginRendering)(cb, &info);
      struct hk_cs *cs = cmd->current_cs.gfx;
      CHECK(cs);
      cs->stats.cmds = 1;
      cmd->state.gfx.render.color_written = 1;
      cmd->state.gfx.render.g17p_zls_touched = VK_IMAGE_ASPECT_DEPTH_BIT;
      cmd->state.gfx.render.g17p_zls_written = VK_IMAGE_ASPECT_DEPTH_BIT;
      unsigned waiting;
      CHECK(end_rendering(cb, &waiting) == 0);

      const bool droppable = cmd->state.pending_z_store.cs == cs;
      const bool expect_drop = droppable && op < OP_ALIAS_QUEUED_COPY;

      switch (op) {
      case OP_QUEUED_COPY_TO_PASS:
      case OP_QUEUED_COPY_TO_CLEAR: {
         const VkBufferCopy2 r = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
            .size = 256,
         };
         const VkCopyBufferInfo2 ci = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
            .srcBuffer = src_buf,
            .dstBuffer = dst_buf,
            .regionCount = 1,
            .pRegions = &r,
         };
         PROC(CmdCopyBuffer2)(cb, &ci);
         break;
      }
      case OP_DIRECT_COPY: {
         const VkBufferCopy2 r[2] = {
            {.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .srcOffset = 0, .dstOffset = 0, .size = 128},
            {.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .srcOffset = 256, .dstOffset = 256, .size = 128},
         };
         const VkCopyBufferInfo2 ci = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
            .srcBuffer = src_buf,
            .dstBuffer = dst_buf,
            .regionCount = 2,
            .pRegions = r,
         };
         PROC(CmdCopyBuffer2)(cb, &ci);
         break;
      }
      case OP_FILL:
         PROC(CmdFillBuffer)(cb, dst_buf, 0, 256, 0x12345678u);
         break;
      case OP_UPDATE: {
         const uint32_t data[4] = {1, 2, 3, 4};
         PROC(CmdUpdateBuffer)(cb, dst_buf, 0, sizeof(data), data);
         break;
      }
      case OP_DEFERRED_MARKER_DRAINED: {
         PROC(CmdWriteBufferMarker2AMD)(
            cb, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, xfer_marker_buf, 0,
            0xdeadbeefu);
         /* A host-visible barrier drains pending transfer-only markers via
          * hk_marker_pending_write() before the next pass begins. */
         const VkMemoryBarrier2 mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
            .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &mb,
         };
         PROC(CmdPipelineBarrier2)(cb, &dep);
         break;
      }
      case OP_IMMEDIATE_MARKER:
         PROC(CmdWriteBufferMarker2AMD)(
            cb, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, imm_marker_buf, 0,
            0x11223344u);
         break;
      case OP_ALIAS_QUEUED_COPY: {
         const VkBufferCopy2 r = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
            .size = 256,
         };
         const VkCopyBufferInfo2 ci = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
            .srcBuffer = src_buf,
            .dstBuffer = alias_buf,
            .regionCount = 1,
            .pRegions = &r,
         };
         PROC(CmdCopyBuffer2)(cb, &ci);
         break;
      }
      case OP_ALIAS_DIRECT_COPY: {
         const VkBufferCopy2 r[2] = {
            {.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .srcOffset = 0, .dstOffset = 0, .size = 128},
            {.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .srcOffset = 256, .dstOffset = 256, .size = 128},
         };
         const VkCopyBufferInfo2 ci = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
            .srcBuffer = alias_buf,
            .dstBuffer = dst_buf,
            .regionCount = 2,
            .pRegions = r,
         };
         PROC(CmdCopyBuffer2)(cb, &ci);
         break;
      }
      case OP_ALIAS_FILL:
         PROC(CmdFillBuffer)(cb, alias_buf, 0, 256, 0xabcdef01u);
         break;
      case OP_ALIAS_UPDATE: {
         const uint32_t data[4] = {5, 6, 7, 8};
         PROC(CmdUpdateBuffer)(cb, alias_buf, 0, sizeof(data), data);
         break;
      }
      case OP_ALIAS_MARKER:
         PROC(CmdWriteBufferMarker2AMD)(
            cb, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, alias_buf, 0,
            0x55667788u);
         break;
      default:
         UNREACHABLE("invalid op");
      }

      CHECK(!cmd->state.deferred_clear_hold);

      if (op == OP_QUEUED_COPY_TO_CLEAR) {
         const VkClearDepthStencilValue ds = {.depth = 1.0f};
         const VkImageSubresourceRange range = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .levelCount = 1,
            .layerCount = 1,
         };
         PROC(CmdClearDepthStencilImage)(
            cb, z.image, VK_IMAGE_LAYOUT_GENERAL, &ds, 1, &range);
      } else {
         PROC(CmdBeginRendering)(cb, &info);
         end_rendering(cb, &waiting);
      }

      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
      const bool dropped = !zls.z_store;
      const bool ok = dropped == expect_drop;
      printf("%s pending_z_store (%s): depth store %s%s\n",
             agx_chip_name(dev->dev.chip), op_names[op],
             dropped ? "dropped" : "kept", ok ? "" : "   WRONG");
      failures += !ok;
      dropped_count += dropped;

      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   PROC(DestroyBuffer)(device, alias_buf, NULL);
   PROC(DestroyBuffer)(device, imm_marker_buf, NULL);
   PROC(DestroyBuffer)(device, xfer_marker_buf, NULL);
   PROC(DestroyBuffer)(device, dst_buf, NULL);
   PROC(DestroyBuffer)(device, src_buf, NULL);
   PROC(FreeMemory)(device, imm_mark_mem, NULL);
   PROC(FreeMemory)(device, xfer_mark_mem, NULL);
   PROC(FreeMemory)(device, dst_mem, NULL);
   PROC(FreeMemory)(device, src_mem, NULL);
   destroy_target(&z);
   destroy_target(&color);
   return dropped_count == OP_ALIAS_QUEUED_COPY;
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
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .multiview = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f11,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const char *const exts[] = {VK_AMD_BUFFER_MARKER_EXTENSION_NAME};
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = ARRAY_SIZE(exts),
      .ppEnabledExtensionNames = exts,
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

   unsigned narrow = 0, dropped = 0, merged = 0;
   for (unsigned samples = 2; samples <= 4; samples *= 2) {
      for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
         context = tests[i].name;
         const bool in_tile = check_pass(pool, &tests[i], samples);
         narrow += in_tile && tests[i].format == NARROW;
         if (!tests[i].zs_mode)
            continue;

         /* The same pass without the resolve of depth or stencil. */
         struct test plain = tests[i];
         plain.zs = 0;
         plain.zs_mode = VK_RESOLVE_MODE_NONE;
         if (plain.area == LARGER_ZS_RESOLVE)
            plain.area = WHOLE;
         const bool alone = check_pass(pool, &plain, samples);
         if (in_tile != alone) {
            printf("%s %ux %s: resolves its colour elsewhere than without the "
                   "depth or stencil resolve   WRONG\n",
                   agx_chip_name(dev->dev.chip), samples, tests[i].name);
            failures++;
         }
      }

      context = "depth and stencil traffic";
      static const VkAttachmentLoadOp loads[] = {LOAD, CLEAR, ANY, KEEP};
      static const VkImageAspectFlags resolved[] = {Z, S, ZS};
      for (unsigned l = 0; l < ARRAY_SIZE(loads); ++l) {
         for (unsigned r = 0; r < ARRAY_SIZE(resolved); ++r) {
            for (enum use use = NOT_USED; use <= WRITTEN; ++use) {
               check_zs_traffic(pool, samples, loads[l], resolved[r], use,
                                false);
               check_zs_traffic(pool, samples, loads[l], resolved[r], use,
                                true);
            }
         }
      }

      context = "render pass";
      const bool alone = check_render_pass(pool, samples, 0, SIZE);
      for (unsigned i = 0; i < 2 * ARRAY_SIZE(resolved); ++i) {
         if (check_render_pass(pool, samples, resolved[i / 2],
                               i & 1 ? 2 * SIZE : SIZE) != alone) {
            printf("%s %ux render pass: resolves its colour elsewhere than "
                   "without the depth or stencil resolve   WRONG\n",
                   agx_chip_name(dev->dev.chip), samples);
            failures++;
         }
      }

      context = "resolve after the pass";
      for (unsigned i = 0; i < 6; ++i) {
         const VkAttachmentLoadOp load = i < 2 ? LOAD : i < 4 ? ANY : CLEAR;
         dropped += check_resolve_after(pool, samples, load, i & 1);
      }

      context = "two passes, the second with one colour";
      merged += check_two_passes(pool, samples, false);
      context = "two passes, the second with both colours";
      merged += check_two_passes(pool, samples, true);
   }
   context = "pending depth store across buffer ops and markers";
   const bool z_store_ops_ok = check_pending_z_store_across_buffer_ops(pool);

   /* The checks above mean nothing if the driver never resolves in the tile. */
   context = "no narrow pass resolves in the tile";
   CHECK(narrow);
   context = "no depth store is dropped after such a resolve";
   CHECK(dropped || !agx_chip_agx3bc_path(dev->dev.chip));
   context = "pending depth store not dropped across disjoint buffer ops";
   CHECK(z_store_ops_ok || !agx_chip_agx3bc_path(dev->dev.chip));
   context = "no passes are merged";
   CHECK(merged || !agx_chip_agx3_path(dev->dev.chip));

   context = "teardown";
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
