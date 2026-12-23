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
   /* RGBA32F: at 4x some chips clear it with a draw if the pass stores it. */
   bool wide;
   /* Follows a pass that only has the depth image. From G15 on the driver
    * merges the two: the clear of the color goes into the first one's stream. */
   bool follows;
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
   {"color not stored, second pass", C | Z, C, Z, .follows = true},
   {"color stored, second pass", C | Z, C, C | Z, .follows = true},
};

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static struct target
create_target(VkFormat format, VkSampleCountFlagBits samples)
{
   struct target t;
   const VkImageAspectFlags aspects = vk_format_aspects(format);
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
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
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspects, 0, 1, 0, 1},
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

static VkRenderingAttachmentInfo
attachment(const struct test *t, VkImageView view, VkImageAspectFlags aspect)
{
   return (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = t->cleared & aspect ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                    : VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = t->stored & aspect ? VK_ATTACHMENT_STORE_OP_STORE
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
   render->g17p_zls_written |= t->attached & ZS & ~t->untouched;
   render->color_written = !!(t->attached & C);
   return cs;
}

/* A pass in the given number of streams. */
static void
check_pass(VkCommandPool pool, const struct test *t,
           VkSampleCountFlagBits samples, unsigned streams)
{
   const enum agx_chip chip = dev->dev.chip;
   struct target color =
      create_target(t->wide ? VK_FORMAT_R32G32B32A32_SFLOAT
                            : VK_FORMAT_R8G8B8A8_UNORM, samples);
   struct target zs = create_target(VK_FORMAT_D32_SFLOAT_S8_UINT, samples);
   const VkRenderingAttachmentInfo color_att = attachment(t, color.view, C);
   const VkRenderingAttachmentInfo z_att = attachment(t, zs.view, Z);
   const VkRenderingAttachmentInfo s_att = attachment(t, zs.view, S);
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = t->part ? (VkRect2D){{40, 24}, {SIZE / 2, SIZE / 2}}
                            : (VkRect2D){{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = !!(t->attached & C),
      .pColorAttachments = &color_att,
      .pDepthAttachment = t->attached & Z ? &z_att : NULL,
      .pStencilAttachment = t->attached & S ? &s_att : NULL,
   };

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
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

   struct hk_cs *before = NULL;
   if (t->follows) {
      VkRenderingInfo depth_only = info;
      depth_only.colorAttachmentCount = 0;
      PROC(CmdBeginRendering)(cb, &depth_only);
      before = draw(cmd, t);
      PROC(CmdEndRendering)(cb);
   }

   PROC(CmdBeginRendering)(cb, &info);
   struct hk_cs *first = cmd->current_cs.gfx, *last = first;
   CHECK(first);
   const bool merged = first == before;
   CHECK(merged || !t->follows || samples > 1 || !agx_chip_agx3_path(chip));
   const bool in_one_piece = first->cr.process_empty_tiles;
   CHECK(draw(cmd, t) == first);
   for (unsigned i = 1; i < streams; ++i) {
      hk_cmd_buffer_end_graphics(cmd);
      last = draw(cmd, t);
      CHECK(last != first);
   }
   PROC(CmdEndRendering)(cb);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));

   /* Why it matters: the first stream stores what draws use, and the next one
    * loads it, whatever the pass asks for. */
   if (last != first) {
      const VkImageAspectFlags used = t->attached & ~t->untouched;
      agx_unpack(NULL, &first->cr.zls_control, ZLS_CONTROL, stored);
      agx_unpack(NULL, &last->cr.zls_control, ZLS_CONTROL, loaded);
      CHECK(!(used & Z) || (stored.z_store && loaded.z_load));
      CHECK(!(used & S) || (stored.s_store && loaded.s_load));
   }

   /* What the clear needs: a tile without geometry has to be written if the
    * pass stores the attachment, or if a later stream loads it again. */
   const VkImageAspectFlags cleared = t->part ? 0 : t->cleared;
   const bool drawn_clear = t->wide && samples > 1 &&
                            agx_chip_uncovered_tile_ms_defect(chip);
   const bool stores_clear =
      cleared & t->stored & ~(drawn_clear ? C : 0);
   const bool keeps_clear =
      streams > 1 && !drawn_clear && (cleared & ~t->stored & ~t->untouched);
   const bool empty = first->cr.process_empty_tiles;
   /* AGX2 also asks for them where a draw clears what the pass stores. */
   const bool ok =
      in_one_piece ==
         (stores_clear || (t->part && (t->cleared & t->stored) &&
                           !agx_chip_agx3_path(chip))) &&
      empty == (in_one_piece || keeps_clear) &&
      (last == first || !last->cr.process_empty_tiles);
   printf("%s %ux %-36s %u streams%s, first one: empty tiles %s%s\n",
          agx_chip_name(chip), samples, t->name, streams,
          merged ? ", merged" : "", empty ? "processed" : "skipped",
          ok ? "" : "   WRONG");
   failures += !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   destroy_target(&color);
   destroy_target(&zs);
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
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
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

   for (unsigned samples = 1; samples <= 4; samples *= 4) {
      for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
         context = tests[i].name;
         for (unsigned streams = 1; streams <= 3; ++streams)
            check_pass(pool, &tests[i], samples, streams);
      }
   }

   context = "teardown";
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
