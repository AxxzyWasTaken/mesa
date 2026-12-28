/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * How vkCmdClearColorImage() and vkCmdClearDepthStencilImage() are recorded
 * (run under the no-op DRM shim, one run per chip).
 *
 * The clear of a compressed image can be a dispatch that writes the compression
 * metadata as plain memory. On M5 and M6 fragment shaders that sample the image
 * afterwards may still decode it with the metadata from before the clear, if it
 * was sampled then. There a render has to clear every compressed level, while
 * the other chips keep the dispatch.
 *
 * A clear of a whole image also waits for the next pass, which can take it as
 * its load operation. That must leave neither a render nor a dispatch behind,
 * and what follows a clear that no pass took has to wait for its render.
 *
 * Copies into a compressed B10G11R11 image write its metadata from dispatches
 * on every AGX3 chip. On M5 and M6 those have to sample each tile first.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "libagx_shaders.h"
#include "vk_drm_syncobj.h"
#include "vk_format.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

/* How often each of the driver's own compute programs was launched */
static unsigned launches_of[LIBAGX_NUM_PROGRAMS];

void __real_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   CHECK(idx < ARRAY_SIZE(launches_of));
   launches_of[idx]++;
   __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
}

#define SIZE  256
#define COLOR VK_IMAGE_ASPECT_COLOR_BIT
#define DEPTH VK_IMAGE_ASPECT_DEPTH_BIT
#define ZS    (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)

static const struct test {
   const char *name;
   VkFormat format;
   /* 0 for one */
   unsigned depth, levels, layers, samples;
   /* A linear image is never compressed. */
   bool linear;
   /* What is cleared: everything, or this one level and layer. */
   bool one;
   unsigned level, layer;
   /* The clear waits for the next pass. */
   bool waits;
} tests[] = {
   {"color", VK_FORMAT_R8G8B8A8_UNORM, .waits = true},
   {"half float color", VK_FORMAT_R16G16B16A16_SFLOAT, .waits = true},
   {"packed float color", VK_FORMAT_B10G11R11_UFLOAT_PACK32, .waits = true},
   {"depth", VK_FORMAT_D32_SFLOAT, .waits = true},
   {"16-bit depth", VK_FORMAT_D16_UNORM, .waits = true},
   {"depth and stencil", VK_FORMAT_D32_SFLOAT_S8_UINT, .waits = true},
   {"stencil", VK_FORMAT_S8_UINT, .waits = true},
   {"linear color", VK_FORMAT_R8G8B8A8_UNORM, .linear = true},
   {"color cube", VK_FORMAT_R8G8B8A8_UNORM, .layers = 6},
   {"depth array", VK_FORMAT_D32_SFLOAT, .layers = 6},
   {"color mipmaps", VK_FORMAT_R8G8B8A8_UNORM, .levels = 9},
   {"color cube mipmaps", VK_FORMAT_R16G16B16A16_SFLOAT, .levels = 9,
    .layers = 6},
   {"one face of a mipmap", VK_FORMAT_R8G8B8A8_UNORM, .levels = 9, .layers = 6,
    .one = true, .level = 1, .layer = 4, .waits = true},
   {"the smallest mipmap", VK_FORMAT_R8G8B8A8_UNORM, .levels = 9, .one = true,
    .level = 8, .waits = true},
   {"3D color", VK_FORMAT_R8G8B8A8_UNORM, .depth = 4},
   {"4x color", VK_FORMAT_R8G8B8A8_UNORM, .samples = 4},
   {"4x depth", VK_FORMAT_D32_SFLOAT, .samples = 4},
};

/* What follows the clear */
enum next {
   /* The end of the command buffer */
   NOTHING,
   /* A pass that loads the cleared image */
   SAME_IMAGE,
   /* A pass that only has another image */
   OTHER_IMAGE,
   /* A copy that waits for the clear */
   COPY,
};
static const char *const next_names[] = {"", ", loaded", ", other pass",
                                         ", copied"};

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
   VkImageAspectFlags aspects;
   unsigned width, height;
};

static struct target
create_target(const struct test *t)
{
   const unsigned level = t->one ? t->level : 0;
   struct target target = {
      .aspects = vk_format_aspects(t->format),
      .width = MAX2(SIZE >> level, 1),
      .height = MAX2(SIZE >> level, 1),
   };
   const bool cube = t->layers == 6 && target.aspects == COLOR;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0,
      .imageType = t->depth ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
      .format = t->format,
      .extent = {SIZE, SIZE, MAX2(t->depth, 1)},
      .mipLevels = MAX2(t->levels, 1),
      .arrayLayers = MAX2(t->layers, 1),
      .samples = MAX2(t->samples, 1),
      .tiling = t->linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
               (target.aspects == COLOR
                   ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                   : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT),
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &target.image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, target.image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &target.memory) ==
         VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, target.image, target.memory, 0) ==
         VK_SUCCESS);
   if (!t->depth) {
      const VkImageViewCreateInfo view = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = target.image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = t->format,
         .subresourceRange = {target.aspects, level, 1, t->one ? t->layer : 0,
                              1},
      };
      CHECK(PROC(CreateImageView)(device, &view, NULL, &target.view) ==
            VK_SUCCESS);
   }
   return target;
}

static void
destroy_target(struct target *t)
{
   PROC(DestroyImageView)(device, t->view, NULL);
   PROC(DestroyImage)(device, t->image, NULL);
   PROC(FreeMemory)(device, t->memory, NULL);
}

static VkBuffer buffer;
static VkDeviceMemory buffer_memory;

static void
create_buffer(void)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = SIZE * SIZE * 8,
      .usage =
         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &buffer_memory) ==
         VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(device, buffer, buffer_memory, 0) ==
         VK_SUCCESS);
}

/* What is in the command buffer: renders, the last of them, and launches. */
struct recorded {
   unsigned renders, launches;
   struct hk_cs *render, *compute;
};

static struct recorded
count(struct hk_cmd_buffer *cmd)
{
   struct recorded r = {0};
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM) {
         r.renders++;
         r.render = cs;
      } else {
         r.launches += cs->stats.cmds;
         r.compute = cs;
      }
   }
   return r;
}

static void
barrier(VkCommandBuffer cb, VkPipelineStageFlags2 stages, VkAccessFlags2 access)
{
   const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = stages,
      .dstAccessMask = access,
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memory,
   };
   PROC(CmdPipelineBarrier2)(cb, &info);
}

/* A pass with one draw that loads and stores the image. */
static void
pass(VkCommandBuffer cb, const struct target *t)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = t->view,
      .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {t->width, t->height}},
      .layerCount = 1,
      .colorAttachmentCount = t->aspects == COLOR,
      .pColorAttachments = &att,
      .pDepthAttachment = t->aspects & DEPTH ? &att : NULL,
      .pStencilAttachment =
         t->aspects & VK_IMAGE_ASPECT_STENCIL_BIT ? &att : NULL,
   };
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   PROC(CmdBeginRendering)(cb, &info);
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false);
   CHECK(cs);
   cs->stats.cmds++;
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   render->g17p_zls_touched |= t->aspects & ZS;
   render->g17p_zls_written |= t->aspects & ZS;
   render->color_written = t->aspects == COLOR;
   PROC(CmdEndRendering)(cb);
}

/* Whether a level of the image has compression metadata. The stencil of a
 * two-plane image can have its own, and one render clears both. */
static bool
compressed(const struct hk_image *image, unsigned level)
{
   for (unsigned p = 0; p < image->plane_count; ++p) {
      if (ail_is_level_logically_compressed(&image->planes[p].layout, level))
         return true;
   }
   return false;
}

static void
check(VkCommandPool pool, const struct test *t, enum next next)
{
   const enum agx_chip chip = dev->dev.chip;
   const bool needs_render =
      chip == AGX_CHIP_G17G || chip == AGX_CHIP_G17S || chip == AGX_CHIP_G18G;
   struct target target = create_target(t);
   const struct test another = {.format = VK_FORMAT_R8G8B8A8_UNORM};
   struct target other = create_target(&another);
   const struct hk_image *image = hk_image_from_handle(target.image);

   const VkImageSubresourceRange range = {
      .aspectMask = target.aspects,
      .baseMipLevel = t->one ? t->level : 0,
      .levelCount = t->one ? 1 : VK_REMAINING_MIP_LEVELS,
      .baseArrayLayer = t->one ? t->layer : 0,
      .layerCount = t->one ? 1 : VK_REMAINING_ARRAY_LAYERS,
   };
   /* One render for each layer or slice of a compressed level, if the chip
    * needs them. Dispatches clear the rest. */
   unsigned renders = 0;
   bool dispatches = false;
   for (unsigned l = range.baseMipLevel;
        l < (t->one ? t->level + 1 : MAX2(t->levels, 1)); ++l) {
      if (needs_render && compressed(image, l))
         renders += t->one ? 1 : MAX2(t->layers, 1) * MAX2(t->depth, 1);
      else
         dispatches = true;
   }
   /* This is what the test is about: don't let it pass with images that aren't
    * compressed. */
   const bool plain = t->linear || (t->one && t->level == 8);
   if (needs_render && !t->samples && !t->depth)
      CHECK(plain == !renders);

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
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);

   if (target.aspects == COLOR) {
      const VkClearColorValue value = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}};
      PROC(CmdClearColorImage)(cb, target.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1,
                               &range);
   } else {
      const VkClearDepthStencilValue value = {0.25f, 3};
      PROC(CmdClearDepthStencilImage)(cb, target.image,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      &value, 1, &range);
   }

   /* The renders are there at once, even if the clear waits for a pass. */
   const bool waits = t->waits && agx_chip_agx3_path(chip);
   struct recorded now = count(cmd);
   struct hk_cs *const clear = now.render;
   bool ok = cmd->state.deferred_clear_count == waits &&
             now.renders == renders && !now.launches == (waits || !dispatches);
   if (waits)
      ok &= cmd->state.deferred_clear[0].vdm_cs == clear;
   if (clear) {
      ok &= clear->cr.process_empty_tiles && !clear->stats.cmds &&
            clear->sync.kind == HK_SYNC_XFER;
   }

   bool taken = false;
   switch (next) {
   case NOTHING:
      break;
   case SAME_IMAGE:
   case OTHER_IMAGE:
      barrier(cb,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                 VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                 VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
      pass(cb, next == SAME_IMAGE ? &target : &other);
      taken = waits && next == SAME_IMAGE;
      renders = (taken ? 0 : renders) + 1;
      /* A pass that loads the image waits for the render that cleared it. */
      now = count(cmd);
      if (clear && next == SAME_IMAGE && !taken) {
         ok &= now.render != clear &&
               now.render->sync.dep[HK_SYNC_VDM].cut == clear;
      }
      break;
   case COPY: {
      barrier(cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
              VK_ACCESS_2_TRANSFER_READ_BIT);
      const VkBufferImageCopy region = {
         .imageSubresource = {target.aspects == ZS ? DEPTH : target.aspects, 0,
                              0, 1},
         .imageExtent = {SIZE, SIZE, 1},
      };
      PROC(CmdCopyImageToBuffer)(cb, target.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer,
                                 1, &region);
      dispatches = true;
      now = count(cmd);
      CHECK(now.compute);
      if (clear)
         ok &= now.compute->sync.dep[HK_SYNC_VDM].cut == clear;
      break;
   }
   }

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   now = count(cmd);
   ok &= !cmd->state.deferred_clear_count && now.renders == renders &&
         !now.launches == (taken || !dispatches);
   printf("%s %s%s: %u renders, %u launches%s\n", agx_chip_name(chip), t->name,
          next_names[next], now.renders, now.launches, ok ? "" : "   WRONG");
   failures += !ok;

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   destroy_target(&target);
   destroy_target(&other);
}

enum copy_extent_kind {
   COPY_ALL = 0,
   COPY_TILE_HALF = 1,
   COPY_PARTIAL_EDGE = 2,
};

/* A copy into a compressed packed float image:
 *  - full-level or tile-aligned sub-rect overwrites only reset the covered
 *    tiles' metadata,
 *  - a sub-tile partial rect resets fully covered interior tiles and
 *    decompresses only the partial boundary strip.
 * On M5/M6 (stale), every metadata write must still sample its tile first. */
static void
check_copy(VkCommandPool pool, bool from_image, enum copy_extent_kind kind)
{
   const enum agx_chip chip = dev->dev.chip;
   const bool stale =
      chip == AGX_CHIP_G17G || chip == AGX_CHIP_G17S || chip == AGX_CHIP_G18G;
   const struct test t = {.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32};
   struct target src = create_target(&t), dst = create_target(&t);
   const bool compr = compressed(hk_image_from_handle(dst.image), 0);
   CHECK(compr || !stale);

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

   memset(launches_of, 0, sizeof(launches_of));
   const VkImageSubresourceLayers layers = {COLOR, 0, 0, 1};
   const uint32_t copy_w =
      kind == COPY_ALL          ? SIZE
      : kind == COPY_TILE_HALF  ? SIZE / 2
                                : SIZE / 2 + 4;
   const VkExtent3D extent = {copy_w, SIZE, 1};
   if (from_image) {
      const VkImageCopy region = {
         .srcSubresource = layers,
         .dstSubresource = layers,
         .extent = extent,
      };
      PROC(CmdCopyImage)(cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                         &region);
   } else {
      const VkBufferImageCopy region = {
         .imageSubresource = layers,
         .imageExtent = extent,
      };
      PROC(CmdCopyBufferToImage)(cb, buffer, dst.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                 &region);
   }
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   CHECK(!vk_command_buffer_has_error(&hk_cmd_buffer_from_handle(cb)->vk));

   const unsigned plain = launches_of[LIBAGX_RESET_COMPRESSION_METADATA(0)] +
                          launches_of[LIBAGX_RESET_COMPRESSION_METADATA(1)];
   const unsigned sampled =
      launches_of[LIBAGX_AGX3_RESET_COMPRESSION_METADATA(0, 0)];
   const unsigned decompress = launches_of[LIBAGX_AGX3_DECOMPRESS(0, 0)];
   const bool r11_path =
      stale || (compr && agx_chip_agx3_path(chip) && !from_image);
   const bool expect_decomp = kind == COPY_PARTIAL_EDGE;
   bool ok = sampled == stale && !(stale && plain);
   if (r11_path)
      ok &= decompress == expect_decomp && plain + sampled == 1;
   static const char *const kind_names[] = {"all", "half", "partial"};
   printf("%s packed float color, %s copied from %s: %u plain resets, %u that "
          "sample, %u decompressions%s\n",
          agx_chip_name(chip), kind_names[kind],
          from_image ? "image" : "buffer", plain, sampled, decompress,
          ok ? "" : "   WRONG");
   failures += !ok;

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   destroy_target(&src);
   destroy_target(&dst);
}

static unsigned
count_agx3_decompresses(void)
{
   unsigned total = 0;
   for (unsigned dim = 0; dim < 3; ++dim)
      total += launches_of[LIBAGX_AGX3_DECOMPRESS(dim, 0)] +
               launches_of[LIBAGX_AGX3_DECOMPRESS(dim, 1)];
   return total;
}

static unsigned
count_fast_clears(void)
{
   unsigned total = 0;
   for (unsigned b = 0; b < 5; ++b) {
      for (unsigned s = 0; s < 3; ++s)
         total += launches_of[LIBAGX_FAST_CLEAR(b, s)];
   }
   return total;
}

/* Compressed STORAGE_BIT render targets cleared in storage-hidden layouts
 * (COLOR_ATTACHMENT_OPTIMAL empty render pass or TRANSFER_DST_OPTIMAL
 * vkCmdClearColorImage) must keep layout_hidden across deferred clear flush
 * and multi-queue signalling submits (0 decompress dispatches), while GENERAL
 * clears, barriers to GENERAL, in_meta clears, and external signals still
 * decompress cleanly. */
static void
check_storage_clear_layout_hidden(VkCommandPool pool)
{
   if (!dev->g17p_storage_decomp.enabled)
      return;

   VkQueue vk_q0;
   PROC(GetDeviceQueue)(device, 0, 0, &vk_q0);
   struct hk_queue *q0 =
      container_of(vk_queue_from_handle(vk_q0), struct hk_queue, vk);
   struct hk_queue q1 = {0};
   hk_g17p_storage_queue_init(dev, &q1, false);

   const struct vk_sync_type mock_syncobj_type = {
      .finish = vk_drm_syncobj_finish,
   };
   struct vk_sync internal_sem = {.type = &mock_syncobj_type};
   struct vk_sync_signal internal_sig = {.sync = &internal_sem};
   struct vk_sync ext_sem = {
      .type = &mock_syncobj_type,
      .flags = VK_SYNC_IS_SHAREABLE,
   };
   struct vk_sync_signal ext_sig = {.sync = &ext_sem};

   const VkCommandBufferAllocateInfo cb_alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   const VkClearColorValue clear_col = {.float32 = {0, 0, 0, 0}};
   uint64_t tl = 100;

   /* Mode 0: Empty vkCmdBeginRendering(COLOR_ATTACHMENT_OPTIMAL) -> EndCB ->
    *         multi-queue internal signal: 0 decompresses.
    * Mode 1: vkCmdClearColorImage(TRANSFER_DST_OPTIMAL) -> EndCB ->
    *         multi-queue internal signal: 0 decompresses.
    * Mode 2: vkCmdClearColorImage(GENERAL) -> EndCB -> multi-queue signal:
    *         must decompress (>= 1).
    * Mode 3: Empty vkCmdBeginRendering(GENERAL) -> EndCB -> multi-queue signal:
    *         must decompress (>= 1).
    * Mode 4: vkCmdClearColorImage(TRANSFER_DST_OPTIMAL) ->
    *         barrier(TRANSFER_DST -> GENERAL, SHADER_SAMPLED_READ_BIT) +
    *         VkMemoryBarrier2 -> EndCB -> multi-queue signal: must decompress.
    * Mode 5: vkCmdClearColorImage(TRANSFER_DST_OPTIMAL) ->
    *         barrier(TRANSFER_DST -> GENERAL, SHADER_STORAGE_READ_BIT) ->
    *         EndCB: decompresses inline at barrier (>= 1).
    * Mode 6: Empty vkCmdBeginRendering(COLOR_ATTACHMENT_OPTIMAL) ->
    *         barrier(COLOR_ATTACHMENT -> GENERAL, SHADER_SAMPLED_READ_BIT) ->
    *         EndCB -> multi-queue signal: must decompress (>= 1).
    * Mode 7: Empty vkCmdBeginRendering(COLOR_ATTACHMENT_OPTIMAL) -> EndCB ->
    *         external signal: must decompress (>= 1).
    * Mode 8: vkCmdClearColorImage(TRANSFER_DST_OPTIMAL) with cmd->in_meta=true
    *         -> EndCB -> multi-queue signal: must decompress (>= 1).
    * Mode 9: Multi-mip non-deferred vkCmdClearColorImage(TRANSFER_DST_OPTIMAL)
    *         -> EndCB -> multi-queue internal signal: 0 decompresses.
    * Mode 10: Multi-mip non-deferred vkCmdClearColorImage(GENERAL) -> EndCB ->
    *          multi-queue signal: must decompress (>= 1).
    * Mode 11: Layered empty vkCmdBeginRendering(COLOR_ATTACHMENT_OPTIMAL)
    *          (non-deferred clear_attachment_as_image) -> 0 decompresses.
    * Mode 12: Layered empty vkCmdBeginRendering(GENERAL)
    *          (non-deferred clear_attachment_as_image) -> must decompress.
    * Mode 13: Replacement clear GENERAL -> TRANSFER_DST_OPTIMAL -> 0 decomps.
    * Mode 14: Replacement clear TRANSFER_DST_OPTIMAL -> GENERAL -> decompress.
    * Mode 15: Hidden clear on non-HOST_VISIBLE memory with a disjoint buffer
    *          -> stays hidden (drains if test device only has HOST_VISIBLE).
    * Mode 16: Hidden clear on memory with an overlapping buffer -> must drain.
    * Mode 17: Hidden clear on HOST_VISIBLE memory with a disjoint buffer ->
    *          must drain (protects against late overlapping buffer + host map). */
   for (unsigned mode = 0; mode < 18; ++mode) {
      const uint32_t mips = (mode == 9 || mode == 10) ? 2 : 1;
      const uint32_t layers = (mode == 11 || mode == 12) ? 2 : 1;
      const VkImageCreateInfo img_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = mips,
         .arrayLayers = layers,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      };
      VkImage img_h;
      CHECK(PROC(CreateImage)(device, &img_info, NULL, &img_h) == VK_SUCCESS);
      VkMemoryRequirements req;
      PROC(GetImageMemoryRequirements)(device, img_h, &req);
      uint32_t mem_type_idx = ffs(req.memoryTypeBits) - 1;
      if (mode == 17) {
         const struct hk_physical_device *pdev = hk_device_physical(dev);
         bool found_hv = false;
         for (uint32_t t = 0; t < pdev->mem_type_count; ++t) {
            if ((req.memoryTypeBits & BITFIELD_BIT(t)) &&
                (pdev->mem_types[t].propertyFlags &
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
               mem_type_idx = t;
               found_hv = true;
               break;
            }
         }
         CHECK(found_hv);
      }
      const VkMemoryAllocateInfo alloc = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize =
            req.size + ((mode == 15 || mode == 17) ? 4096 : 0),
         .memoryTypeIndex = mem_type_idx,
      };
      VkDeviceMemory mem_h;
      CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &mem_h) == VK_SUCCESS);
      CHECK(PROC(BindImageMemory)(device, img_h, mem_h, 0) == VK_SUCCESS);

      VkBuffer shared_buf = VK_NULL_HANDLE;
      if (mode == 15 || mode == 16 || mode == 17) {
         const VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 256,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
         };
         CHECK(PROC(CreateBuffer)(device, &bci, NULL, &shared_buf) ==
               VK_SUCCESS);
         const VkDeviceSize buf_off =
            (mode == 15 || mode == 17) ? req.size : 0;
         CHECK(PROC(BindBufferMemory)(device, shared_buf, mem_h, buf_off) ==
               VK_SUCCESS);
      }

      /* Creating a STORAGE_BIT view activates g17p_storage_decomp tracking. */
      const VkImageViewCreateInfo view_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img_h,
         .viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                : VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .subresourceRange = {COLOR, 0, 1, 0, layers},
      };
      VkImageView view_h;
      CHECK(PROC(CreateImageView)(device, &view_info, NULL, &view_h) ==
            VK_SUCCESS);

      struct hk_image *img = hk_image_from_handle(img_h);
      CHECK(img->g17p_storage_decomp);
      CHECK(__atomic_load_n(&img->g17p_storage_view_created, __ATOMIC_ACQUIRE));

      const VkImageSubresourceRange range = {COLOR, 0, mips, 0, layers};
      VkCommandBuffer cb;
      CHECK(PROC(AllocateCommandBuffers)(device, &cb_alloc, &cb) == VK_SUCCESS);
      struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
      memset(launches_of, 0, sizeof(launches_of));
      CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);

      if (mode == 0 || mode == 3 || mode == 6 || mode == 7 || mode == 11 ||
          mode == 12 || mode == 15 || mode == 16 || mode == 17) {
         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = view_h,
            .imageLayout = (mode == 3 || mode == 12)
                              ? VK_IMAGE_LAYOUT_GENERAL
                              : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue.color = clear_col,
         };
         const VkRenderingInfo rp = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {SIZE, SIZE}},
            .layerCount = layers,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         PROC(CmdBeginRendering)(cb, &rp);
         PROC(CmdEndRendering)(cb);
      } else if (mode == 13 || mode == 14) {
         PROC(CmdClearColorImage)(
            cb, img_h,
            mode == 13 ? VK_IMAGE_LAYOUT_GENERAL
                       : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            &clear_col, 1, &range);
         PROC(CmdClearColorImage)(
            cb, img_h,
            mode == 13 ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                       : VK_IMAGE_LAYOUT_GENERAL,
            &clear_col, 1, &range);
      } else {
         if (mode == 8)
            cmd->in_meta = true;
         PROC(CmdClearColorImage)(
            cb, img_h,
            (mode == 2 || mode == 10) ? VK_IMAGE_LAYOUT_GENERAL
                                      : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            &clear_col, 1, &range);
         if (mode == 8)
            cmd->in_meta = false;
      }

      if (mode == 4 || mode == 5 || mode == 6) {
         const VkMemoryBarrier2 mem_bar = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         };
         const VkImageMemoryBarrier2 img_bar = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = mode == 6
                               ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
                               : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            .srcAccessMask = mode == 6 ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                                       : VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = mode == 5 ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT
                                       : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = mode == 6 ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                   : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = img_h,
            .subresourceRange = range,
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = mode == 4 ? 1 : 0,
            .pMemoryBarriers = mode == 4 ? &mem_bar : NULL,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &img_bar,
         };
         PROC(CmdPipelineBarrier2)(cb, &dep);
      }

      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));

      struct vk_command_buffer *cbs[1] = {&cmd->vk};
      struct vk_queue_submit submit = {
         .command_buffer_count = 1,
         .command_buffers = cbs,
         .signal_count = 1,
         .signals = mode == 7 ? &ext_sig : &internal_sig,
      };
      struct hk_g17p_storage_submit_ctx ctx;
      struct vk_queue_submit *effective = NULL;
      CHECK(hk_g17p_storage_submit_prepare(dev, q0, &submit, &ctx,
                                           &effective) == VK_SUCCESS);

      const unsigned fc = count_fast_clears();
      const unsigned decomp = count_agx3_decompresses();
      VK_FROM_HANDLE(hk_device_memory, mem_obj, mem_h);
      const bool expect_hidden =
         (mode == 0 || mode == 1 || mode == 9 || mode == 11 || mode == 13 ||
          (mode == 15 && !mem_obj->host_visible));
      bool ok = fc >= 1;
      if (expect_hidden) {
         ok &= (effective == &submit && decomp == 0);
      } else if (mode == 5) {
         ok &= (effective == &submit && decomp >= 1 &&
                cmd->g17p_storage.dirty.size == 0);
      } else {
         ok &= (effective != &submit && decomp >= 1);
      }
      printf("%s storage-clear layout_hidden mode %u (host_visible=%u): "
             "fast_clears=%u decompresses=%u spliced=%u%s\n",
             agx_chip_name(dev->dev.chip), mode, mem_obj->host_visible, fc,
             decomp, effective != &submit, ok ? "" : "   WRONG");
      failures += !ok;

      hk_g17p_storage_submit_retire(dev, q0, &ctx, VK_SUCCESS, tl++);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      PROC(DestroyImageView)(device, view_h, NULL);
      if (shared_buf != VK_NULL_HANDLE)
         PROC(DestroyBuffer)(device, shared_buf, NULL);
      PROC(DestroyImage)(device, img_h, NULL);
      PROC(FreeMemory)(device, mem_h, NULL);
   }

   hk_g17p_storage_queue_finish(dev, &q1);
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
   uint32_t devices = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &devices, &pdev) >=
            VK_SUCCESS &&
         devices == 1);
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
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
   create_buffer();

   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      context = tests[i].name;
      check(pool, &tests[i], NOTHING);
      check(pool, &tests[i], OTHER_IMAGE);
      if (tests[i].depth || tests[i].samples || tests[i].linear)
         continue;
      check(pool, &tests[i], SAME_IMAGE);
      check(pool, &tests[i], COPY);
   }

   context = "copy";
   for (unsigned from_image = 0; from_image < 2; ++from_image) {
      check_copy(pool, from_image, COPY_ALL);
      check_copy(pool, from_image, COPY_TILE_HALF);
      check_copy(pool, from_image, COPY_PARTIAL_EDGE);
   }

   context = "storage clear layout_hidden";
   check_storage_clear_layout_hidden(pool);

   context = "teardown";
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
