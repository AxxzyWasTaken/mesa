/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A pass that clears several layers of a depth/stencil image and draws nothing,
 * and passes that load one of these layers each (run under the no-op DRM shim,
 * one run per chip). Games clear all cascades of a shadow map this way.
 *
 * The tiles of a later pass can start from the clear value (struct
 * hk_zclear_state) if its layer was cleared as a whole and nothing may have
 * written the layer since. In any other case the pass has to load. Every case
 * says which layers may start from which value, separately for depth and
 * stencil. No case may start a layer that the clear left alone: one outside the
 * view, outside the pass or outside the view mask.
 *
 * Most chips turn such a clear into a fill. M5 keeps it as a render if the
 * image is compressed, so every case runs with and without compression.
 */
#include "agx_device_aurora.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_queue.h"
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
static VkCommandPool pool;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

#define SIZE     256
#define MAX_CBS  24
#define MAX_VIEW 64

#define C  VK_IMAGE_ASPECT_COLOR_BIT
#define Z  VK_IMAGE_ASPECT_DEPTH_BIT
#define S  VK_IMAGE_ASPECT_STENCIL_BIT
#define ZS (Z | S)

#define D16   VK_FORMAT_D16_UNORM
#define D32S8 VK_FORMAT_D32_SFLOAT_S8_UINT

#define ATT  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
#define READ VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL

static bool compress;

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkFormat format;
   unsigned layers;
};

/* Views live until the end of a case. */
static VkImageView views[MAX_VIEW];
static unsigned view_count;

/* The command buffers of a case, in submission order. */
static VkCommandBuffer cbs[MAX_CBS];
static unsigned cb_count;

static struct target
create_target(VkFormat format, unsigned layers, unsigned levels)
{
   struct target t = {.format = format, .layers = layers};
   const bool zs = vk_format_aspects(format) & ZS;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = levels,
      .arrayLayers = layers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               (zs ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                   : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
   };
   if (!compress)
      dev->dev.debug |= AGX_DBG_NOCOMPRESS;
   CHECK(PROC(CreateImage)(device, &info, NULL, &t.image) == VK_SUCCESS);
   dev->dev.debug &= ~AGX_DBG_NOCOMPRESS;
   VK_FROM_HANDLE(hk_image, image, t.image);
   CHECK(compress || !image->planes[0].layout.compressed);

   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, t.image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &t.memory) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, t.image, t.memory, 0) == VK_SUCCESS);
   return t;
}

static VkImageView
create_view(const struct target *t, unsigned level, unsigned base,
            unsigned count)
{
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = t->image,
      .viewType =
         count > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = t->format,
      .subresourceRange = {vk_format_aspects(t->format), level, 1, base, count},
   };
   CHECK(view_count < MAX_VIEW);
   VkImageView *view = &views[view_count++];
   CHECK(PROC(CreateImageView)(device, &info, NULL, view) == VK_SUCCESS);
   return *view;
}

static VkCommandBuffer
allocate(VkCommandBufferLevel level)
{
   const VkCommandBufferAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = level,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &info, &cb) == VK_SUCCESS);
   return cb;
}

static VkCommandBuffer
begin(void)
{
   CHECK(cb_count < MAX_CBS);
   VkCommandBuffer cb = cbs[cb_count++] =
      allocate(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &info) == VK_SUCCESS);
   return cb;
}

static void
end(VkCommandBuffer cb)
{
   CHECK(!vk_command_buffer_has_error(&hk_cmd_buffer_from_handle(cb)->vk));
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
}

static void
transition(VkCommandBuffer cb, const struct target *t, VkImageLayout from,
           VkImageLayout to, unsigned base, unsigned count)
{
   const VkImageMemoryBarrier2 image = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
      .oldLayout = from,
      .newLayout = to,
      .image = t->image,
      .subresourceRange = {vk_format_aspects(t->format), 0, 1, base, count},
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &image,
   };
   PROC(CmdPipelineBarrier2)(cb, &info);
}

struct pass {
   const struct target *t;
   /* The view: by default all layers of the image. */
   unsigned level, base, count;
   /* Layers of the pass, by default those of the view. */
   unsigned layers;
   uint32_t view_mask;
   /* What it attaches, by default what the format has; the rest of it is
    * loaded and stored if it is not in one of these. */
   VkImageAspectFlags attached, clear, drop;
   float depth;
   uint32_t stencil;
   bool part, draws;
   VkRenderingFlags flags;
   VkImageView color;
};

/* Returns the stream that the pass began with, while it was recorded. */
static struct hk_cs *
render(VkCommandBuffer cb, struct pass p)
{
   const VkImageAspectFlags has = vk_format_aspects(p.t->format);
   const VkImageAspectFlags attached = p.attached ? p.attached : has;
   const unsigned count = p.count ? p.count : p.t->layers;
   const uint32_t size = SIZE >> p.level;
   const VkClearDepthStencilValue value = {p.depth, p.stencil};
   VkRenderingAttachmentInfo att[2];
   const VkImageView view = create_view(p.t, p.level, p.base, count);
   for (unsigned i = 0; i < 2; ++i) {
      const VkImageAspectFlags aspect = i ? S : Z;
      att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = view,
         .imageLayout = ATT,
         .loadOp = p.clear & aspect ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                    : VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = p.drop & aspect ? VK_ATTACHMENT_STORE_OP_DONT_CARE
                                    : VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue.depthStencil = value,
      };
   }
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = p.color,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = p.flags,
      .renderArea.extent = {p.part ? size / 2 : size, size},
      .layerCount = p.view_mask ? 1 : p.layers ? p.layers : count,
      .viewMask = p.view_mask,
      .colorAttachmentCount = p.color != VK_NULL_HANDLE,
      .pColorAttachments = &color,
      .pDepthAttachment = attached & Z ? &att[0] : NULL,
      .pStencilAttachment = attached & S ? &att[1] : NULL,
   };
   PROC(CmdBeginRendering)(cb, &info);
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   struct hk_cs *cs = NULL;
   if (p.draws) {
      /* Pretend that a draw tested and wrote depth and stencil. */
      cs = hk_cmd_buffer_get_cs(cmd, false);
      CHECK(cs);
      cs->stats.cmds++;
      cmd->state.gfx.render.g17p_zls_touched |= attached;
      cmd->state.gfx.render.g17p_zls_written |= attached;
   }
   PROC(CmdEndRendering)(cb);
   return cs;
}

/* A pass that loads one layer and draws, in a command buffer of its own. */
static struct hk_cs *
load_layer(const struct target *t, unsigned layer)
{
   VkCommandBuffer cb = begin();
   struct hk_cs *cs = render(
      cb, (struct pass){.t = t, .base = layer, .count = 1, .draws = true});
   end(cb);
   return cs;
}

static void
clear_pass(struct pass p)
{
   VkCommandBuffer cb = begin();
   render(cb, p);
   end(cb);
}

/* Decide as a submission of all command buffers does. */
static void
resolve(void)
{
   struct vk_command_buffer *cmds[MAX_CBS];
   for (unsigned i = 0; i < cb_count; ++i)
      cmds[i] = &hk_cmd_buffer_from_handle(cbs[i])->vk;
   hk_zclear_resolve(dev, cmds, cb_count, true);
}

static unsigned
streams(VkCommandBuffer cb, enum hk_cs_type type)
{
   unsigned n = 0;
   list_for_each_entry(struct hk_cs, cs,
                       &hk_cmd_buffer_from_handle(cb)->control_streams, node)
      n += cs->type == type;
   return n;
}

static void
report(bool ok, const char *what, unsigned layer)
{
   printf("%s %s, %scompressed, %s: layer %u %s\n", ok ? "ok  " : "FAIL",
          agx_chip_name(dev->dev.chip), compress ? "" : "un", context, layer,
          what);
   failures += !ok;
}

enum start { LOADS, STARTS };

/* The recorded pass always loads, because a later submission may need it. */
static void
expect_depth(const struct hk_cs *cs, unsigned layer, enum start start,
             uint32_t value)
{
   if (!hk_zclear_device_enabled(dev))
      start = LOADS;
   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
   report(zls.z_load && hk_zclear_stream_starts_depth(cs) == start &&
             (!start || cs->zclear.depth.value == value),
          start ? "starts from the depth" : "loads the depth", layer);
}

static void
expect_stencil(const struct hk_cs *cs, unsigned layer, enum start start,
               uint32_t value)
{
   if (!hk_zclear_device_enabled(dev))
      start = LOADS;
   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
   report(zls.s_load && hk_zclear_stream_starts_stencil(cs) == start &&
             (!start || cs->zclear.stencil.value == value),
          start ? "starts from the stencil" : "loads the stencil", layer);
}

static void
finish(struct target *t)
{
   PROC(FreeCommandBuffers)(device, pool, cb_count, cbs);
   cb_count = 0;
   for (unsigned i = 0; i < view_count; ++i)
      PROC(DestroyImageView)(device, views[i], NULL);
   view_count = 0;
   PROC(DestroyImage)(device, t->image, NULL);
   PROC(FreeMemory)(device, t->memory, NULL);
}

/* Loads every layer. The layers in the mask start from the value. */
static void
expect_layers(const struct target *t, uint32_t mask, uint32_t value)
{
   struct hk_cs *cs[32];
   CHECK(t->layers <= ARRAY_SIZE(cs));
   for (unsigned i = 0; i < t->layers; ++i)
      cs[i] = load_layer(t, i);
   resolve();
   for (unsigned i = 0; i < t->layers; ++i)
      expect_depth(cs[i], i, mask & BITFIELD_BIT(i) ? STARTS : LOADS, value);
}

/* As a game does it: the image can be sampled between the clear and the first
 * draw, and each cascade has a command buffer. */
static void
check_cascades(void)
{
   context = "cascades";
   struct target t = create_target(D16, 3, 1);
   VkCommandBuffer clear = begin();
   render(clear, (struct pass){.t = &t, .clear = Z, .depth = 1.0f});
   transition(clear, &t, ATT, READ, 0, 3);
   end(clear);

   /* The case that only a render of several layers covers. */
   VK_FROM_HANDLE(hk_image, image, t.image);
   if (dev->dev.chip == AGX_CHIP_G17S && compress) {
      CHECK(image->planes[0].layout.compressed);
      CHECK(streams(clear, HK_CS_VDM) == 1 && streams(clear, HK_CS_CDM) == 0);
   }

   struct hk_cs *cs[3];
   for (unsigned i = 0; i < 3; ++i) {
      VkCommandBuffer cb = begin();
      transition(cb, &t, READ, ATT, i, 1);
      cs[i] = render(cb, (struct pass){
                            .t = &t, .base = i, .count = 1, .draws = true});
      end(cb);
   }
   /* The second pass on a layer has to see what the first one drew. */
   struct hk_cs *again = load_layer(&t, 1);
   resolve();
   for (unsigned i = 0; i < 3; ++i)
      expect_depth(cs[i], i, STARTS, 0xffff);
   expect_depth(again, 1, LOADS, 0);
   finish(&t);

   context = "same command buffer";
   t = create_target(D16, 3, 1);
   VkCommandBuffer cb = begin();
   render(cb, (struct pass){.t = &t, .clear = Z, .depth = 0.0f});
   for (unsigned i = 0; i < 3; ++i)
      cs[i] = render(cb, (struct pass){
                            .t = &t, .base = i, .count = 1, .draws = true});
   end(cb);
   resolve();
   for (unsigned i = 0; i < 3; ++i)
      expect_depth(cs[i], i, STARTS, 0);
   finish(&t);
}

/* Clears that cover only some of the image, or none of it as a whole. */
static void
check_coverage(void)
{
   context = "view of layers 1 and 2";
   struct target t = create_target(D16, 5, 1);
   clear_pass((struct pass){
      .t = &t, .base = 1, .count = 2, .clear = Z, .depth = 1.0f});
   expect_layers(&t, 0x6, 0xffff);
   finish(&t);

   /* Only a fill names the layers of the pass, so layers 0 and 1 may do
    * either. */
   context = "pass with fewer layers than its view";
   t = create_target(D16, 3, 1);
   clear_pass(
      (struct pass){.t = &t, .layers = 2, .clear = Z, .depth = 1.0f});
   struct hk_cs *cs = load_layer(&t, 2);
   resolve();
   expect_depth(cs, 2, LOADS, 0);
   finish(&t);

   static const uint32_t masks[] = {0x1, 0x3, 0x5, 0x6};
   for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
      context = "view mask";
      t = create_target(D16, 3, 1);
      clear_pass((struct pass){
         .t = &t, .view_mask = masks[m], .clear = Z, .depth = 1.0f});
      struct hk_cs *layer[3];
      for (unsigned i = 0; i < 3; ++i)
         layer[i] = load_layer(&t, i);
      resolve();
      for (unsigned i = 0; i < 3; ++i) {
         if (!(masks[m] & BITFIELD_BIT(i)))
            expect_depth(layer[i], i, LOADS, 0);
      }
      finish(&t);
   }

   context = "part of the area";
   t = create_target(D16, 3, 1);
   clear_pass(
      (struct pass){.t = &t, .clear = Z, .depth = 1.0f, .part = true});
   expect_layers(&t, 0, 0);
   finish(&t);

   context = "clear of level 1";
   t = create_target(D16, 3, 2);
   clear_pass((struct pass){.t = &t, .level = 1, .clear = Z, .depth = 1.0f});
   expect_layers(&t, 0, 0);
   finish(&t);

   context = "more layers than are tracked";
   t = create_target(D16, HK_ZCLEAR_LAYERS + 1, 1);
   clear_pass((struct pass){.t = &t, .clear = Z, .depth = 1.0f});
   expect_layers(&t, 0, 0);
   finish(&t);
}

/* Passes that clear all layers but don't leave the value in them. */
static void
check_not_stored(void)
{
   context = "clear with a draw";
   struct target t = create_target(D16, 3, 1);
   clear_pass(
      (struct pass){.t = &t, .clear = Z, .depth = 1.0f, .draws = true});
   expect_layers(&t, 0, 0);
   finish(&t);

   context = "clear that is not stored";
   t = create_target(D16, 3, 1);
   clear_pass((struct pass){.t = &t, .clear = Z, .drop = Z, .depth = 1.0f});
   expect_layers(&t, 0, 0);
   finish(&t);

   context = "suspended clear, draw after it resumes";
   t = create_target(D16, 3, 1);
   VkCommandBuffer cb = begin();
   render(cb, (struct pass){.t = &t,
                            .clear = Z,
                            .depth = 1.0f,
                            .flags = VK_RENDERING_SUSPENDING_BIT});
   render(cb, (struct pass){.t = &t,
                            .clear = Z,
                            .depth = 1.0f,
                            .draws = true,
                            .flags = VK_RENDERING_RESUMING_BIT});
   end(cb);
   expect_layers(&t, 0, 0);
   finish(&t);
}

/* A write between the clear and the loads, in the command buffer of the clear
 * or in the next one, takes away the layers it reaches. A pass leaves the
 * others. A transfer may take away all of the image, so only the layer it
 * writes is checked. */
static void
check_writes(bool same_cb)
{
   enum { DRAW, DRAW_ALL, FILL, CLEAR_PASS, COPY, NUM_WRITES };
   static const char *const names[NUM_WRITES] = {
      "draw to layer 1", "draw to all layers", "vkCmdClear* of layer 1",
      "other clear of layers 1 and 2", "copy to layer 1"};
   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = SIZE * SIZE * 2,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   };
   VkBuffer buffer;
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &memory) == VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(device, buffer, memory, 0) == VK_SUCCESS);

   for (unsigned w = 0; w < NUM_WRITES; ++w) {
      context = names[w];
      struct target t = create_target(D16, 3, 1);
      VkCommandBuffer cb = begin();
      render(cb, (struct pass){.t = &t, .clear = Z, .depth = 1.0f});
      if (!same_cb) {
         end(cb);
         cb = begin();
      }
      const VkImageSubresourceRange layer1 = {Z, 0, 1, 1, 1};
      const VkClearDepthStencilValue zero = {0.0f, 0};
      const VkBufferImageCopy region = {
         .imageSubresource = {Z, 0, 1, 1},
         .imageExtent = {16, 16, 1},
      };
      switch (w) {
      case DRAW:
         render(cb, (struct pass){
                       .t = &t, .base = 1, .count = 1, .draws = true});
         break;
      case DRAW_ALL:
         render(cb, (struct pass){.t = &t, .draws = true});
         break;
      case FILL:
         PROC(CmdClearDepthStencilImage)(cb, t.image, VK_IMAGE_LAYOUT_GENERAL,
                                         &zero, 1, &layer1);
         break;
      case CLEAR_PASS:
         render(cb, (struct pass){.t = &t,
                                  .base = 1,
                                  .count = 2,
                                  .clear = Z,
                                  .depth = 0.0f});
         break;
      case COPY:
         PROC(CmdCopyBufferToImage)(cb, buffer, t.image,
                                    VK_IMAGE_LAYOUT_GENERAL, 1, &region);
         break;
      }
      end(cb);

      struct hk_cs *cs[3];
      for (unsigned i = 0; i < 3; ++i)
         cs[i] = load_layer(&t, i);
      resolve();
      for (unsigned i = 0; i < 3; ++i) {
         const bool old = w != DRAW_ALL &&
                          (i == 0 || (i == 2 && w != CLEAR_PASS));
         const bool cleared = (w == FILL && i == 1) || (w == CLEAR_PASS && i);
         if ((w == FILL || w == COPY) && i != 1)
            continue;
         expect_depth(cs[i], i, old || cleared ? STARTS : LOADS,
                      old ? 0xffff : 0);
      }
      finish(&t);
   }
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, memory, NULL);
}

/* Depth and stencil are cleared, stored and loaded on their own. */
static void
check_aspects(void)
{
   static const struct {
      const char *name;
      VkImageAspectFlags attached, clear, drop, starts;
   } tests[] = {
      {"depth and stencil", ZS, ZS, 0, ZS},
      {"depth, stencil loaded", ZS, Z, 0, Z},
      {"stencil, depth loaded", ZS, S, 0, S},
      {"depth, stencil not attached", Z, Z, 0, Z},
      {"stencil, depth not attached", S, S, 0, S},
      {"both, stencil not stored", ZS, ZS, S, Z},
      {"both, depth not stored", ZS, ZS, Z, S},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      context = tests[i].name;
      struct target t = create_target(D32S8, 3, 1);
      clear_pass((struct pass){.t = &t,
                               .attached = tests[i].attached,
                               .clear = tests[i].clear,
                               .drop = tests[i].drop,
                               .depth = 0.5f,
                               .stencil = 0x12a});
      struct hk_cs *cs[3];
      for (unsigned l = 0; l < 3; ++l)
         cs[l] = load_layer(&t, l);
      resolve();
      for (unsigned l = 0; l < 3; ++l) {
         expect_depth(cs[l], l, tests[i].starts & Z ? STARTS : LOADS,
                      fui(0.5f));
         expect_stencil(cs[l], l, tests[i].starts & S ? STARTS : LOADS, 0x2a);
      }
      finish(&t);
   }

   /* The same layer of the other aspect keeps its value. */
   context = "depth of layer 1 written";
   struct target t = create_target(D32S8, 3, 1);
   clear_pass(
      (struct pass){.t = &t, .clear = ZS, .depth = 0.5f, .stencil = 0x2a});
   clear_pass((struct pass){
      .t = &t, .base = 1, .count = 1, .attached = Z, .draws = true});
   struct hk_cs *cs[3];
   for (unsigned l = 0; l < 3; ++l)
      cs[l] = load_layer(&t, l);
   resolve();
   for (unsigned l = 0; l < 3; ++l) {
      expect_depth(cs[l], l, l == 1 ? LOADS : STARTS, fui(0.5f));
      expect_stencil(cs[l], l, STARTS, 0x2a);
   }
   finish(&t);
}

/* Colour of a pass with several layers isn't tracked. */
static void
check_color(void)
{
   context = "with a color";
   struct target t = create_target(D16, 3, 1);
   struct target color = create_target(VK_FORMAT_R8G8B8A8_UNORM, 3, 1);
   VkCommandBuffer cb = begin();
   render(cb, (struct pass){.t = &t,
                            .clear = Z,
                            .depth = 1.0f,
                            .color = create_view(&color, 0, 0, 3)});
   end(cb);
   if (streams(cb, HK_CS_VDM))
      CHECK(hk_cmd_buffer_from_handle(cb)->cclear.layer_count == 0);
   expect_layers(&t, 0x7, 0xffff);
   finish(&t);
   PROC(DestroyImage)(device, color.image, NULL);
   PROC(FreeMemory)(device, color.memory, NULL);
}

/* End-to-end multi-layer dead-clear VDM recording (hk_end_rendering) +
 * submit-time selection (hk_queue_select_dead_clear_vdms) on real VkDevice
 * command buffers, both cross-CB and intra-CB, plus partial/hazard refusals. */
static void
check_multilayer_dead_clear(void)
{
   if (!hk_zclear_device_enabled(dev) || !agx_uses_fragment_attachments(&dev->dev))
      return;

   /* 1. Cross-CB: 4-layer D16 clear in cb0 + 4 single-layer LOAD_OP_LOAD
    *    cascades in cb1..cb4 (no READ transition in between). */
   context = "multilayer dead-clear cross-CB";
   {
      struct target t = create_target(D16, 4, 1);
      VkCommandBuffer clear_cb = begin();
      render(clear_cb, (struct pass){.t = &t, .clear = Z, .depth = 1.0f});
      end(clear_cb);

      const bool has_vdm =
         streams(clear_cb, HK_CS_VDM) == 1 && streams(clear_cb, HK_CS_CDM) == 0;
      if (has_vdm) {
         struct hk_cs *clear_cs = list_first_entry(
            &hk_cmd_buffer_from_handle(clear_cb)->control_streams, struct hk_cs,
            node);
         CHECK(clear_cs->dead_clear != NULL);
         CHECK(clear_cs->dead_clear->plane_count == 4);

         struct hk_cs *cs[4];
         for (unsigned l = 0; l < 4; ++l)
            cs[l] = load_layer(&t, l);
         resolve();
         for (unsigned l = 0; l < 4; ++l)
            expect_depth(cs[l], l, STARTS, 0xffff);

         struct vk_command_buffer *vk_cbs[MAX_CBS];
         for (unsigned i = 0; i < cb_count; ++i)
            vk_cbs[i] = &hk_cmd_buffer_from_handle(cbs[i])->vk;
         struct vk_queue_submit sub = {
            .command_buffer_count = cb_count,
            .command_buffers = vk_cbs,
         };
         bool strip[5] = {0}, pet[5] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 5, strip, pet);
         CHECK(n == 1);
         CHECK(strip[0] && !pet[0]);
         for (unsigned l = 0; l < 4; ++l)
            CHECK(!strip[1 + l] && pet[1 + l]);
      }
      finish(&t);
   }

   /* 2. Intra-CB: 4-layer D16 clear + 4 single-layer LOAD_OP_LOAD cascades in
    *    one command buffer. */
   context = "multilayer dead-clear intra-CB";
   {
      struct target t = create_target(D16, 4, 1);
      VkCommandBuffer cb = begin();
      render(cb, (struct pass){.t = &t, .clear = Z, .depth = 1.0f});
      struct hk_cs *cs[4];
      for (unsigned l = 0; l < 4; ++l) {
         cs[l] = render(cb, (struct pass){
                               .t = &t, .base = l, .count = 1, .draws = true});
      }
      end(cb);

      if (streams(cb, HK_CS_VDM) == 5 && streams(cb, HK_CS_CDM) == 0) {
         resolve();
         for (unsigned l = 0; l < 4; ++l)
            expect_depth(cs[l], l, STARTS, 0xffff);
         struct vk_command_buffer *vk_cbs[1] = {
            &hk_cmd_buffer_from_handle(cb)->vk,
         };
         struct vk_queue_submit sub = {
            .command_buffer_count = 1,
            .command_buffers = vk_cbs,
         };
         bool strip[5] = {0}, pet[5] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 5, strip, pet);
         CHECK(n == 1);
         CHECK(strip[0] && !pet[0]);
         for (unsigned l = 0; l < 4; ++l)
            CHECK(!strip[1 + l] && pet[1 + l]);
      }
      finish(&t);
   }

   /* 3. Partial consumption (3 of 4 layers) must NOT strip the 4-layer VDM. */
   context = "multilayer dead-clear partial 3/4";
   {
      struct target t = create_target(D16, 4, 1);
      VkCommandBuffer clear_cb = begin();
      render(clear_cb, (struct pass){.t = &t, .clear = Z, .depth = 1.0f});
      end(clear_cb);

      if (streams(clear_cb, HK_CS_VDM) == 1 &&
          streams(clear_cb, HK_CS_CDM) == 0) {
         for (unsigned l = 0; l < 3; ++l)
            load_layer(&t, l);
         resolve();
         struct vk_command_buffer *vk_cbs[MAX_CBS];
         for (unsigned i = 0; i < cb_count; ++i)
            vk_cbs[i] = &hk_cmd_buffer_from_handle(cbs[i])->vk;
         struct vk_queue_submit sub = {
            .command_buffer_count = cb_count,
            .command_buffers = vk_cbs,
         };
         bool strip[4] = {0}, pet[4] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 4, strip, pet);
         CHECK(n == 0);
         for (unsigned s = 0; s < 4; ++s)
            CHECK(!strip[s] && !pet[s]);
      }
      finish(&t);
   }

   /* 4. Intervening ATT->READ transition before cascades must NOT strip. */
   context = "multilayer dead-clear ATT->READ barrier";
   {
      struct target t = create_target(D16, 4, 1);
      VkCommandBuffer clear_cb = begin();
      render(clear_cb, (struct pass){.t = &t, .clear = Z, .depth = 1.0f});
      transition(clear_cb, &t, ATT, READ, 0, 4);
      end(clear_cb);

      if (streams(clear_cb, HK_CS_VDM) == 1 &&
          streams(clear_cb, HK_CS_CDM) == 0) {
         for (unsigned l = 0; l < 4; ++l) {
            VkCommandBuffer cb = begin();
            transition(cb, &t, READ, ATT, l, 1);
            render(cb, (struct pass){
                          .t = &t, .base = l, .count = 1, .draws = true});
            end(cb);
         }
         resolve();
         struct vk_command_buffer *vk_cbs[MAX_CBS];
         for (unsigned i = 0; i < cb_count; ++i)
            vk_cbs[i] = &hk_cmd_buffer_from_handle(cbs[i])->vk;
         struct vk_queue_submit sub = {
            .command_buffer_count = cb_count,
            .command_buffers = vk_cbs,
         };
         bool strip[5] = {0}, pet[5] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 5, strip, pet);
         CHECK(n == 0);
         for (unsigned s = 0; s < 5; ++s)
            CHECK(!strip[s] && !pet[s]);
      }
      finish(&t);
   }

   /* 5. Combined D32S8 4-layer clear (8 planes: 4 depth + 4 stencil) + 4
    *    single-layer cascades loading both depth and stencil strips cleanly. */
   context = "multilayer dead-clear D32S8 full ZS";
   {
      struct target t = create_target(D32S8, 4, 1);
      VkCommandBuffer clear_cb = begin();
      render(clear_cb, (struct pass){
                          .t = &t, .clear = ZS, .depth = 1.0f, .stencil = 7});
      end(clear_cb);

      if (streams(clear_cb, HK_CS_VDM) == 1 &&
          streams(clear_cb, HK_CS_CDM) == 0) {
         struct hk_cs *clear_cs = list_first_entry(
            &hk_cmd_buffer_from_handle(clear_cb)->control_streams, struct hk_cs,
            node);
         CHECK(clear_cs->dead_clear != NULL);
         CHECK(clear_cs->dead_clear->plane_count == 8);

         struct hk_cs *cs[4];
         for (unsigned l = 0; l < 4; ++l)
            cs[l] = load_layer(&t, l);
         resolve();
         for (unsigned l = 0; l < 4; ++l) {
            expect_depth(cs[l], l, STARTS, fui(1.0f));
            expect_stencil(cs[l], l, STARTS, 7);
         }

         struct vk_command_buffer *vk_cbs[MAX_CBS];
         for (unsigned i = 0; i < cb_count; ++i)
            vk_cbs[i] = &hk_cmd_buffer_from_handle(cbs[i])->vk;
         struct vk_queue_submit sub = {
            .command_buffer_count = cb_count,
            .command_buffers = vk_cbs,
         };
         bool strip[5] = {0}, pet[5] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 5, strip, pet);
         CHECK(n == 1);
         CHECK(strip[0] && !pet[0]);
         for (unsigned l = 0; l < 4; ++l)
            CHECK(!strip[1 + l] && pet[1 + l]);
      }
      finish(&t);
   }

   /* 6. Combined D32S8 4-layer clear + 4 single-layer depth-only cascades
    *    leaves all 4 stencil planes unconsumed and must NOT strip. */
   context = "multilayer dead-clear D32S8 depth-only refusal";
   {
      struct target t = create_target(D32S8, 4, 1);
      VkCommandBuffer clear_cb = begin();
      render(clear_cb, (struct pass){
                          .t = &t, .clear = ZS, .depth = 1.0f, .stencil = 7});
      end(clear_cb);

      if (streams(clear_cb, HK_CS_VDM) == 1 &&
          streams(clear_cb, HK_CS_CDM) == 0) {
         for (unsigned l = 0; l < 4; ++l) {
            VkCommandBuffer cb = begin();
            render(cb, (struct pass){.t = &t,
                                     .base = l,
                                     .count = 1,
                                     .attached = Z,
                                     .draws = true});
            end(cb);
         }
         resolve();
         struct vk_command_buffer *vk_cbs[MAX_CBS];
         for (unsigned i = 0; i < cb_count; ++i)
            vk_cbs[i] = &hk_cmd_buffer_from_handle(cbs[i])->vk;
         struct vk_queue_submit sub = {
            .command_buffer_count = cb_count,
            .command_buffers = vk_cbs,
         };
         bool strip[5] = {0}, pet[5] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 5, strip, pet);
         CHECK(n == 0);
         for (unsigned s = 0; s < 5; ++s)
            CHECK(!strip[s] && !pet[s]);
      }
      finish(&t);
   }
}

/* The pass comes from a secondary command buffer. */
static void
check_secondary(void)
{
   context = "secondary command buffer";
   struct target t = create_target(D16, 3, 1);
   VkCommandBuffer secondary = allocate(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
   const VkCommandBufferInheritanceInfo inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
   };
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .pInheritanceInfo = &inheritance,
   };
   CHECK(PROC(BeginCommandBuffer)(secondary, &info) == VK_SUCCESS);
   render(secondary, (struct pass){.t = &t, .clear = Z, .depth = 1.0f});
   end(secondary);

   VkCommandBuffer cb = begin();
   PROC(CmdExecuteCommands)(cb, 1, &secondary);
   end(cb);
   expect_layers(&t, 0x7, 0xffff);
   PROC(FreeCommandBuffers)(device, pool, 1, &secondary);
   finish(&t);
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
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &f13,
      .multiview = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f11,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   for (unsigned i = 0; i < 2; ++i) {
      compress = i == 0;
      check_cascades();
      check_coverage();
      check_not_stored();
      check_writes(false);
      check_writes(true);
      check_aspects();
      check_color();
      check_multilayer_dead_clear();
      check_secondary();
   }

   context = "teardown";
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
