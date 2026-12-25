/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Tile loads of contents that a layout transition discarded
 * (hk_undef_contents.h), run under the no-op DRM shim, one run per chip.
 *
 * Every scene is recorded and submitted twice through the API: as the driver
 * records it, and with the list of discarded subresources emptied before each
 * render pass, which is what the driver does without the list. The two must
 * have the same streams, the same stores, the same partial-render programs and
 * the same dependencies, both as recorded and as the submission resolves them
 * for the vertex and the fragment half of each render. They may differ only in
 * the loads a scene says are gone.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_frame_anatomy.h"
#include "hk_image.h"
#include "hk_render_pack.h"
#include "hk_undef_contents.h"

#include "aurora_packtest_shaders.h"
#include "hk_undef_load_shaders.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

static const char *context = "setup";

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
static VkQueue queue;
static PFN_vkGetDeviceProcAddr gdpa;

static PFN_vkVoidFunction
proc(const char *name)
{
   PFN_vkVoidFunction p = gdpa(device, name);
   if (!p) {
      fprintf(stderr, "FAIL no %s\n", name);
      exit(1);
   }
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))

#define WIDTH  2560
#define HEIGHT 1440
/* The size of the images that a compute dispatch may draw (hk_fs2cs.h). */
#define SMALL 256

enum image {
   /* What a deferred renderer fills first: colours and depth-stencil. */
   ALBEDO,
   EMISSIVE,
   NORMAL,
   MOTION,
   LIGHT,
   DEPTH,
   NUM_GBUFFER,

   OTHER = NUM_GBUFFER,
   /* Two levels and two layers. */
   ARRAY,
   VOLUME,
   MSAA,
   RESOLVED,
   SMALL_A,
   SMALL_B,
   SMALL_C,
   /* In the memory of ALBEDO. */
   ALBEDO_ALIAS,
   NUM_IMAGES,
};
#define NUM_COLORS   DEPTH
#define GBUFFER_MASK BITFIELD_MASK(NUM_GBUFFER)
/* Colours, depth and stencil. */
#define GBUFFER_PLANES (NUM_COLORS + 2)

static const struct {
   VkFormat format;
   VkImageType type;
   unsigned levels, layers, depth, samples;
} image_info[NUM_IMAGES] = {
#define IMAGE_2D(f) {f, VK_IMAGE_TYPE_2D, 1, 1, 1, 1}
   [ALBEDO] = IMAGE_2D(VK_FORMAT_R8G8B8A8_UNORM),
   [EMISSIVE] = IMAGE_2D(VK_FORMAT_R16G16B16A16_SFLOAT),
   [NORMAL] = IMAGE_2D(VK_FORMAT_A2B10G10R10_UNORM_PACK32),
   [MOTION] = IMAGE_2D(VK_FORMAT_R16G16_SFLOAT),
   [LIGHT] = IMAGE_2D(VK_FORMAT_B10G11R11_UFLOAT_PACK32),
   [DEPTH] = IMAGE_2D(VK_FORMAT_D32_SFLOAT_S8_UINT),
   [OTHER] = IMAGE_2D(VK_FORMAT_R8G8B8A8_UNORM),
   [ARRAY] = {VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D, 2, 2, 1, 1},
   [VOLUME] = {VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D, 1, 1, 4, 1},
   [MSAA] = {VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D, 1, 1, 1, 4},
   [RESOLVED] = IMAGE_2D(VK_FORMAT_R8G8B8A8_UNORM),
   [SMALL_A] = IMAGE_2D(VK_FORMAT_R8G8B8A8_UNORM),
   [SMALL_B] = IMAGE_2D(VK_FORMAT_R16G16B16A16_SFLOAT),
   [SMALL_C] = IMAGE_2D(VK_FORMAT_A2B10G10R10_UNORM_PACK32),
   [ALBEDO_ALIAS] = IMAGE_2D(VK_FORMAT_R8G8B8A8_UNORM),
};

static VkExtent2D
image_extent(enum image i)
{
   return i >= SMALL_A && i <= SMALL_C ? (VkExtent2D){SMALL, SMALL}
                                       : (VkExtent2D){WIDTH, HEIGHT};
}

static struct {
   VkImage image;
   VkDeviceMemory memory;
   /* One layer of one level each, [level][layer]; the volume has slices. */
   VkImageView views[2][2];
   /* All layers of one level each, when arrayLayers > 1. */
   VkImageView array_views[2];
} images[NUM_IMAGES];

static VkBuffer buffer, index_buffer;
static VkEvent event;
static VkCommandPool pool;
static VkPipelineLayout layout;
static VkDescriptorSet set;
static VkPipeline pipeline;

/* Whether the pass being recorded may use the list. */
static bool tracking;
/* Whether the transitions that discard contents wait for nothing. */
static bool no_source;

static VkImageLayout
attachment_layout(enum image i)
{
   return i == DEPTH ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                     : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
}

static VkImageAspectFlags
image_aspects(enum image i)
{
   return i == DEPTH ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
                     : VK_IMAGE_ASPECT_COLOR_BIT;
}

#define ATT_STAGES                                                             \
   (VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |                          \
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |                             \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
#define ATT_WRITES                                                             \
   (VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |                                   \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
#define ATT_READS                                                              \
   (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |                                    \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT)

static VkImageMemoryBarrier2
image_barrier(enum image i, VkImageLayout from, VkImageLayout to)
{
   return (VkImageMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = ATT_STAGES,
      .srcAccessMask = ATT_WRITES,
      .dstStageMask = ATT_STAGES,
      .dstAccessMask = ATT_WRITES | ATT_READS,
      .oldLayout = from,
      .newLayout = to,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = images[i].image,
      .subresourceRange = {image_aspects(i), 0, VK_REMAINING_MIP_LEVELS, 0,
                           VK_REMAINING_ARRAY_LAYERS},
   };
}

static void
barriers(VkCommandBuffer cb, const VkImageMemoryBarrier2 *b, unsigned count)
{
   PROC(CmdPipelineBarrier2)(cb, &(VkDependencyInfo){
                                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                    .imageMemoryBarrierCount = count,
                                    .pImageMemoryBarriers = b,
                                 });
}

/* One barrier for each image of the mask, all in one command. */
static void
transition(VkCommandBuffer cb, unsigned mask, VkImageLayout from,
           VkImageLayout to)
{
   VkImageMemoryBarrier2 b[NUM_IMAGES];
   unsigned count = 0;
   u_foreach_bit(i, mask)
      b[count++] = image_barrier(i, from, to);
   barriers(cb, b, count);
}

static void
discard(VkCommandBuffer cb, unsigned mask)
{
   VkImageMemoryBarrier2 b[NUM_IMAGES];
   unsigned count = 0;
   u_foreach_bit(i, mask) {
      b[count] =
         image_barrier(i, VK_IMAGE_LAYOUT_UNDEFINED, attachment_layout(i));
      if (no_source) {
         b[count].srcStageMask = VK_PIPELINE_STAGE_2_NONE;
         b[count].srcAccessMask = VK_ACCESS_2_NONE;
      }
      count++;
   }
   barriers(cb, b, count);
}

static void
memory_barrier(VkCommandBuffer cb)
{
   const VkMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask =
         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   PROC(CmdPipelineBarrier2)(cb, &(VkDependencyInfo){
                                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                    .memoryBarrierCount = 1,
                                    .pMemoryBarriers = &b,
                                 });
}

struct pass {
   /* The attachments, in the order of their colour slots. */
   unsigned mask;
   unsigned level, layer, layers;
   VkAttachmentLoadOp load;
   /* The colours that the pass clears instead. */
   unsigned clear;
   VkAttachmentStoreOp color_store;
   /* Leaves out the last column of pixels. */
   bool partial;
   /* The attachments that nothing draws. */
   unsigned untouched;
   VkRenderingFlags flags;
   /* Draws with this instead of vkCmdClearAttachments(). */
   VkPipeline draw;
   bool indexed;
};

#define LOAD      VK_ATTACHMENT_LOAD_OP_LOAD
#define CLEAR     VK_ATTACHMENT_LOAD_OP_CLEAR
#define DONT_CARE VK_ATTACHMENT_LOAD_OP_DONT_CARE

static void
pass(VkCommandBuffer cb, const struct pass *p)
{
   VkRenderingAttachmentInfo color[NUM_IMAGES], depth;
   VkClearAttachment clears[NUM_IMAGES];
   unsigned count = 0, clear_count = 0;

   const unsigned layers = p->layers ? p->layers : 1;

   u_foreach_bit(i, p->mask) {
      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = layers > 1 ? images[i].array_views[p->level]
                                 : images[i].views[p->level][p->layer],
         .imageLayout = attachment_layout(i),
         .loadOp = p->clear & BITFIELD_BIT(i) ? CLEAR : p->load,
         .storeOp = i == DEPTH ? VK_ATTACHMENT_STORE_OP_STORE : p->color_store,
      };
      if (i == DEPTH) {
         clears[clear_count] = (VkClearAttachment){
            .aspectMask = image_aspects(i),
            .clearValue.depthStencil = {0.5f, 1},
         };
         depth = att;
      } else {
         clears[clear_count] = (VkClearAttachment){
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .colorAttachment = count,
         };
         color[count++] = att;
      }
      clear_count += !(p->untouched & BITFIELD_BIT(i));
   }

   const VkExtent2D size = image_extent(ffs(p->mask) - 1);
   const VkExtent2D extent = {u_minify(size.width, p->level),
                              u_minify(size.height, p->level)};
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = p->flags,
      .renderArea.extent = {extent.width - p->partial, extent.height},
      .layerCount = layers,
      .colorAttachmentCount = count,
      .pColorAttachments = color,
      .pDepthAttachment = p->mask & BITFIELD_BIT(DEPTH) ? &depth : NULL,
      .pStencilAttachment = p->mask & BITFIELD_BIT(DEPTH) ? &depth : NULL,
   };
   if (!tracking)
      hk_cmd_buffer_from_handle(cb)->undef_contents.count = 0;
   PROC(CmdBeginRendering)(cb, &info);
   if (p->draw) {
      const VkViewport viewport = {
         .width = extent.width,
         .height = extent.height,
         .maxDepth = 1,
      };
      PROC(CmdSetViewport)(cb, 0, 1, &viewport);
      PROC(CmdSetScissor)(cb, 0, 1, &info.renderArea);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p->draw);
      if (p->indexed) {
         PROC(CmdBindIndexBuffer)(cb, index_buffer, 0, VK_INDEX_TYPE_UINT16);
         PROC(CmdDrawIndexed)(cb, 6, 1, 0, 0, 0);
      } else {
         PROC(CmdDraw)(cb, 3, 1, 0, 0);
      }
   } else if (clear_count) {
      /* Writes a part of each attachment, as geometry does. */
      const VkClearRect rect = {
         .rect = {{16, 16}, {extent.width / 2, extent.height / 2}},
         .layerCount = layers,
      };
      PROC(CmdClearAttachments)(cb, clear_count, clears, 1, &rect);
   }
   PROC(CmdEndRendering)(cb);
}

#define PASS(cb, ...) pass(cb, &(struct pass){__VA_ARGS__})

/* Work between the transitions and the pass that loads. */

static void
fill_buffer(VkCommandBuffer cb)
{
   PROC(CmdFillBuffer)(cb, buffer, 0, VK_WHOLE_SIZE, 0);
}

/* The driver appends a repeated dispatch to the open stream without acquiring
 * it, but not while the profiler this test reads the renders with is on. */
static void
dispatch_unprofiled(VkCommandBuffer cb)
{
   struct hk_frame_anatomy *const profiler = dev->frame_anatomy;
   dev->frame_anatomy = NULL;
   PROC(CmdDispatch)(cb, 1, 1, 1);
   dev->frame_anatomy = profiler;
}

static void
dispatch(VkCommandBuffer cb)
{
   static const uint32_t push[4];
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                               &set, 0, NULL);
   PROC(CmdPushConstants)(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(push), push);
   dispatch_unprofiled(cb);
}

static void
dispatch_again(VkCommandBuffer cb)
{
   dispatch_unprofiled(cb);
}

static void
copy_to_image(VkCommandBuffer cb)
{
   const VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {64, 64, 1},
   };
   PROC(CmdCopyBufferToImage)(cb, buffer, images[ALBEDO].image,
                              VK_IMAGE_LAYOUT_GENERAL, 1, &region);
}

static void
copy_buffer(VkCommandBuffer cb)
{
   const VkBufferCopy region = {.dstOffset = 1024, .size = 512};
   PROC(CmdCopyBuffer)(cb, buffer, buffer, 1, &region);
}

static void
clear_image(VkCommandBuffer cb, enum image i)
{
   const VkClearColorValue value = {.float32 = {1, 0, 0, 1}};
   const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                          1};
   PROC(CmdClearColorImage)(cb, images[i].image, VK_IMAGE_LAYOUT_GENERAL,
                            &value, 1, &range);
}

static void
clear_color_image(VkCommandBuffer cb)
{
   clear_image(cb, ALBEDO);
}

static void
clear_depth_image(VkCommandBuffer cb)
{
   const VkClearDepthStencilValue value = {1.0f, 0};
   const VkImageSubresourceRange range = {image_aspects(DEPTH), 0, 1, 0, 1};
   PROC(CmdClearDepthStencilImage)(cb, images[DEPTH].image,
                                   VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
}

static void
render_other(VkCommandBuffer cb)
{
   PASS(cb, .mask = BITFIELD_BIT(OTHER), .load = CLEAR);
}

static void
wait_event(VkCommandBuffer cb)
{
   const VkMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
      .dstStageMask = ATT_STAGES,
      .dstAccessMask = ATT_READS,
   };
   PROC(CmdWaitEvents2)(cb, 1, &event,
                        &(VkDependencyInfo){
                           .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                           .memoryBarrierCount = 1,
                           .pMemoryBarriers = &b,
                        });
}

static void
acquire_albedo(VkCommandBuffer cb)
{
   VkImageMemoryBarrier2 b =
      image_barrier(ALBEDO, VK_IMAGE_LAYOUT_GENERAL, attachment_layout(ALBEDO));
   b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
   b.dstQueueFamilyIndex = 0;
   barriers(cb, &b, 1);
}

static void
more_transitions(VkCommandBuffer cb)
{
   transition(cb, BITFIELD_BIT(ALBEDO), attachment_layout(ALBEDO),
              VK_IMAGE_LAYOUT_GENERAL);
   memory_barrier(cb);
   transition(cb, BITFIELD_BIT(ALBEDO), VK_IMAGE_LAYOUT_GENERAL,
              attachment_layout(ALBEDO));
}

static void
execute_secondary(VkCommandBuffer cb)
{
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer secondary;
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &secondary) == VK_SUCCESS);
   const VkCommandBufferInheritanceInfo inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
   };
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .pInheritanceInfo = &inheritance,
   };
   CHECK(PROC(BeginCommandBuffer)(secondary, &bi) == VK_SUCCESS);
   copy_to_image(secondary);
   CHECK(PROC(EndCommandBuffer)(secondary) == VK_SUCCESS);
   PROC(CmdExecuteCommands)(cb, 1, &secondary);
}

/* Whole scenes. */

static void
load_kept_contents(VkCommandBuffer cb)
{
   u_foreach_bit(i, GBUFFER_MASK) {
      const VkImageMemoryBarrier2 b =
         image_barrier(i, VK_IMAGE_LAYOUT_GENERAL, attachment_layout(i));
      barriers(cb, &b, 1);
   }
   PASS(cb, .mask = GBUFFER_MASK, .load = LOAD);
}

/* The next frame of an engine that renders two in one command buffer: the
 * G-buffer waits for the earlier one it overwrites. */
static void
gbuffer_twice(VkCommandBuffer cb)
{
   PASS(cb, .mask = GBUFFER_MASK, .load = CLEAR);
   render_other(cb);
   discard(cb, GBUFFER_MASK);
   PASS(cb, .mask = GBUFFER_MASK, .load = LOAD);
}

/* The second pass may continue the first one in tile memory. */
static void
gbuffer_continued(VkCommandBuffer cb)
{
   PASS(cb, .mask = GBUFFER_MASK, .load = CLEAR);
   discard(cb, GBUFFER_MASK);
   PASS(cb, .mask = GBUFFER_MASK, .load = LOAD);
}

/* The transition stands for the first pass alone. */
static void
gbuffer_two_passes(VkCommandBuffer cb)
{
   discard(cb, GBUFFER_MASK);
   PASS(cb, .mask = GBUFFER_MASK, .load = LOAD);
   render_other(cb);
   memory_barrier(cb);
   PASS(cb, .mask = GBUFFER_MASK, .load = LOAD);
}

static void
discard_one(VkCommandBuffer cb)
{
   discard(cb, BITFIELD_BIT(NORMAL));
   PASS(cb, .mask = GBUFFER_MASK, .load = LOAD);
}

static void
discard_depth_only(VkCommandBuffer cb)
{
   VkImageMemoryBarrier2 b =
      image_barrier(DEPTH, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
   b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
   barriers(cb, &b, 1);
   PASS(cb, .mask = BITFIELD_BIT(DEPTH), .load = LOAD);
}

static void
depth_split_aspects(VkCommandBuffer cb)
{
   VkImageMemoryBarrier2 b[2] = {
      image_barrier(DEPTH, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL),
      image_barrier(DEPTH, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL),
   };
   b[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
   b[1].subresourceRange.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
   barriers(cb, b, ARRAY_SIZE(b));
   PASS(cb, .mask = BITFIELD_BIT(DEPTH), .load = LOAD);
}

static void
array_split_layers(VkCommandBuffer cb)
{
   VkImageMemoryBarrier2 b[2] = {
      image_barrier(ARRAY, VK_IMAGE_LAYOUT_UNDEFINED, attachment_layout(ARRAY)),
      image_barrier(ARRAY, VK_IMAGE_LAYOUT_UNDEFINED, attachment_layout(ARRAY)),
   };
   b[0].subresourceRange =
      (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   b[1].subresourceRange =
      (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1, 1};
   barriers(cb, b, ARRAY_SIZE(b));
   PASS(cb, .mask = BITFIELD_BIT(ARRAY), .level = 0, .layers = 2, .load = LOAD);
}

static void
array_split_layers_partial(VkCommandBuffer cb)
{
   VkImageMemoryBarrier2 b =
      image_barrier(ARRAY, VK_IMAGE_LAYOUT_UNDEFINED, attachment_layout(ARRAY));
   b.subresourceRange =
      (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   barriers(cb, &b, 1);
   PASS(cb, .mask = BITFIELD_BIT(ARRAY), .level = 0, .layers = 2, .load = LOAD);
}

/* More than 16 split per-subresource barriers before a G-buffer pass: the
 * split ARRAY and DEPTH barriers coalesce and the 64-entry list retains all
 * targets. */
static void
many_barriers_before_gbuffer(VkCommandBuffer cb)
{
   VkImageMemoryBarrier2 b[17];
   unsigned n = 0;
   for (unsigned lvl = 0; lvl < 2; ++lvl) {
      for (unsigned lay = 0; lay < 2; ++lay) {
         b[n] = image_barrier(ARRAY, VK_IMAGE_LAYOUT_UNDEFINED,
                              attachment_layout(ARRAY));
         b[n].subresourceRange = (VkImageSubresourceRange){
            VK_IMAGE_ASPECT_COLOR_BIT, lvl, 1, lay, 1};
         ++n;
      }
   }
   const enum image extras[] = {OTHER,   MSAA,    RESOLVED,
                                SMALL_A, SMALL_B, SMALL_C};
   for (unsigned i = 0; i < ARRAY_SIZE(extras); ++i) {
      b[n++] = image_barrier(extras[i], VK_IMAGE_LAYOUT_UNDEFINED,
                             attachment_layout(extras[i]));
   }
   for (enum image i = ALBEDO; i < DEPTH; ++i) {
      b[n++] =
         image_barrier(i, VK_IMAGE_LAYOUT_UNDEFINED, attachment_layout(i));
   }
   b[n] = image_barrier(DEPTH, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
   b[n++].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
   b[n] = image_barrier(DEPTH, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL);
   b[n++].subresourceRange.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
   CHECK(n == ARRAY_SIZE(b));
   barriers(cb, b, n);
   PASS(cb, .mask = GBUFFER_MASK, .load = LOAD);
}

static void
partial_area(VkCommandBuffer cb)
{
   discard(cb, GBUFFER_MASK);
   PASS(cb, .mask = GBUFFER_MASK, .load = LOAD, .partial = true);
}

static void
suspended(VkCommandBuffer cb)
{
   discard(cb, BITFIELD_BIT(ALBEDO));
   PASS(cb, .mask = BITFIELD_BIT(ALBEDO), .load = LOAD,
        .flags = VK_RENDERING_SUSPENDING_BIT);
   PASS(cb, .mask = BITFIELD_BIT(ALBEDO), .load = LOAD,
        .flags = VK_RENDERING_RESUMING_BIT);
}

static void
array_all(VkCommandBuffer cb)
{
   discard(cb, BITFIELD_BIT(ARRAY));
   PASS(cb, .mask = BITFIELD_BIT(ARRAY), .level = 1, .layer = 1, .load = LOAD);
}

static void
discard_range(VkCommandBuffer cb, unsigned level, unsigned layer)
{
   VkImageMemoryBarrier2 b =
      image_barrier(ARRAY, VK_IMAGE_LAYOUT_UNDEFINED, attachment_layout(ARRAY));
   b.subresourceRange =
      (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, level, 1, layer, 1};
   barriers(cb, &b, 1);
   PASS(cb, .mask = BITFIELD_BIT(ARRAY), .level = 1, .layer = 1, .load = LOAD);
}

static void
array_same(VkCommandBuffer cb)
{
   discard_range(cb, 1, 1);
}

static void
array_other_level(VkCommandBuffer cb)
{
   discard_range(cb, 0, 1);
}

static void
array_other_layer(VkCommandBuffer cb)
{
   discard_range(cb, 1, 0);
}

static void
volume(VkCommandBuffer cb)
{
   discard(cb, BITFIELD_BIT(VOLUME));
   PASS(cb, .mask = BITFIELD_BIT(VOLUME), .load = LOAD);
}

/* The driver may resolve in the pass before the transition: then no work of
 * its own tells that the image has contents again. */
static void
resolve(VkCommandBuffer cb)
{
   PASS(cb, .mask = BITFIELD_BIT(MSAA), .load = CLEAR);
   VkImageMemoryBarrier2 b[] = {
      image_barrier(MSAA, attachment_layout(MSAA),
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
      image_barrier(RESOLVED, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(b); ++i) {
      b[i].dstStageMask = VK_PIPELINE_STAGE_2_RESOLVE_BIT;
      b[i].dstAccessMask =
         i ? VK_ACCESS_2_TRANSFER_WRITE_BIT : VK_ACCESS_2_TRANSFER_READ_BIT;
   }
   barriers(cb, b, ARRAY_SIZE(b));
   const VkImageResolve region = {
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .extent = {WIDTH, HEIGHT, 1},
   };
   PROC(CmdResolveImage)(
      cb, images[MSAA].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      images[RESOLVED].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
   VkImageMemoryBarrier2 after =
      image_barrier(RESOLVED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    attachment_layout(RESOLVED));
   after.srcStageMask = VK_PIPELINE_STAGE_2_RESOLVE_BIT;
   after.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   barriers(cb, &after, 1);
   PASS(cb, .mask = BITFIELD_BIT(RESOLVED), .load = LOAD);
}

#define COLOR_MASK BITFIELD_MASK(NUM_COLORS)
/* A pass that binds every colour of the G-buffer and draws only the first, as
 * one does for decals or emissive geometry. */
#define UNDRAWN (COLOR_MASK & ~BITFIELD_BIT(ALBEDO))

static void
untouched_dont_care(VkCommandBuffer cb)
{
   PASS(cb, .mask = COLOR_MASK, .load = DONT_CARE, .untouched = UNDRAWN);
}

static void
untouched_load(VkCommandBuffer cb)
{
   PASS(cb, .mask = COLOR_MASK, .load = LOAD, .untouched = UNDRAWN);
}

static void
untouched_discarded(VkCommandBuffer cb)
{
   discard(cb, COLOR_MASK);
   PASS(cb, .mask = COLOR_MASK, .load = LOAD, .untouched = UNDRAWN);
}

/* A later pass draws what the first one left alone. */
static void
untouched_then_drawn(VkCommandBuffer cb)
{
   PASS(cb, .mask = COLOR_MASK, .load = DONT_CARE, .untouched = UNDRAWN);
   memory_barrier(cb);
   PASS(cb, .mask = COLOR_MASK, .load = LOAD);
}

/* The same after a depth prepass that binds the colours. */
static void
prepass_then_drawn(VkCommandBuffer cb)
{
   PASS(cb, .mask = GBUFFER_MASK, .load = DONT_CARE, .untouched = COLOR_MASK);
   memory_barrier(cb);
   PASS(cb, .mask = GBUFFER_MASK, .load = LOAD);
}

struct scene {
   const char *name;
   /* A whole scene, or work between discarding the G-buffer and loading it. */
   void (*record)(VkCommandBuffer cb);
   void (*between)(VkCommandBuffer cb);
   void (*before)(VkCommandBuffer cb);
   /* Planes that no render loads any more because of the list, and planes that
    * renders load with it, over the whole scene. */
   unsigned dropped, left;
   /* An image the application could present. */
   unsigned presentable;
   /* The number of stores, less one; 0 if a chip may continue a pass. */
   unsigned stores_plus_1;
   /* A chip may continue a pass, which loads nothing either way. */
   bool may_merge;
   /* A chip may clear an image with work of its own instead of in the pass. */
   bool may_work;
   /* The last render overwrites what an earlier one wrote. */
   bool waits;
   /* The transitions wait for nothing. */
   bool no_source;
};
#define STORES(n) .stores_plus_1 = (n) + 1

static const struct scene scenes[] = {
   {"G-buffer", .dropped = GBUFFER_PLANES, STORES(GBUFFER_PLANES)},
   {"G-buffer over an earlier one", gbuffer_twice, .dropped = GBUFFER_PLANES,
    .waits = true, STORES(2 * GBUFFER_PLANES + 1)},
   {"G-buffer right after an earlier one", gbuffer_continued,
    .dropped = GBUFFER_PLANES, .may_merge = true},
   {"no source stage", .no_source = true, .dropped = GBUFFER_PLANES,
    STORES(GBUFFER_PLANES)},
   {"later transitions and a memory barrier", .between = more_transitions,
    .dropped = GBUFFER_PLANES, STORES(GBUFFER_PLANES)},
   {"one of six images", discard_one, .dropped = 1, .left = GBUFFER_PLANES - 1,
    STORES(GBUFFER_PLANES)},
   {"depth without stencil", discard_depth_only, .dropped = 1, .left = 1,
    STORES(2)},
   {"depth and stencil split barriers", depth_split_aspects, .dropped = 2,
    STORES(2)},
   {"split per-layer barriers", array_split_layers, .dropped = 1, STORES(1)},
   {"more than 16 split barriers before G-buffer", many_barriers_before_gbuffer,
    .dropped = GBUFFER_PLANES, STORES(GBUFFER_PLANES)},
   {"all levels and layers", array_all, .dropped = 1, STORES(1)},
   {"the level and layer rendered to", array_same, .dropped = 1, STORES(1)},

   /* What the list must not claim. */
   {"only one of two layers discarded", array_split_layers_partial, .left = 1,
    STORES(1)},
   {"no transition from undefined", load_kept_contents, .left = GBUFFER_PLANES,
    STORES(GBUFFER_PLANES)},
   {"the second pass after it", gbuffer_two_passes, .dropped = GBUFFER_PLANES,
    .left = GBUFFER_PLANES, .waits = true, STORES(2 * GBUFFER_PLANES + 1)},
   {"another level", array_other_level, .left = 1, STORES(1)},
   {"another layer", array_other_layer, .left = 1, STORES(1)},
   {"a slice of a volume", volume, .left = 1, STORES(1)},
   {"part of the render area", partial_area, .left = GBUFFER_PLANES,
    STORES(GBUFFER_PLANES)},
   {"a suspended pass", suspended, .left = 1, .may_merge = true},
   {"a presentable image", .presentable = BITFIELD_BIT(ALBEDO),
    .dropped = GBUFFER_PLANES - 1, .left = 1, STORES(GBUFFER_PLANES)},
   {"ownership of one image", .between = acquire_albedo,
    .dropped = GBUFFER_PLANES - 1, .left = 1, STORES(GBUFFER_PLANES)},
   {"a buffer fill between", .between = fill_buffer, .left = GBUFFER_PLANES,
    STORES(GBUFFER_PLANES)},
   {"a buffer copy between", .between = copy_buffer, .left = GBUFFER_PLANES,
    STORES(GBUFFER_PLANES)},
   {"a dispatch between", .between = dispatch, .left = GBUFFER_PLANES,
    STORES(GBUFFER_PLANES)},
   {"a repeated dispatch between", .before = dispatch,
    .between = dispatch_again, .left = GBUFFER_PLANES, STORES(GBUFFER_PLANES)},
   {"a repeated dispatch, no source stage", .before = dispatch,
    .between = dispatch_again, .no_source = true, .left = GBUFFER_PLANES,
    STORES(GBUFFER_PLANES)},
   {"a copy to an image between", .between = copy_to_image,
    .left = GBUFFER_PLANES, STORES(GBUFFER_PLANES)},
   {"a secondary command buffer between", .between = execute_secondary,
    .left = GBUFFER_PLANES, STORES(GBUFFER_PLANES)},
   {"a colour clear between", .between = clear_color_image, .may_work = true,
    .dropped = GBUFFER_PLANES - 1, STORES(GBUFFER_PLANES)},
   {"a depth-stencil clear between", .between = clear_depth_image,
    .may_work = true, .dropped = NUM_COLORS, STORES(GBUFFER_PLANES)},
   {"another render between", .between = render_other, .left = GBUFFER_PLANES,
    STORES(GBUFFER_PLANES + 1)},
   {"an event wait between", .between = wait_event, .left = GBUFFER_PLANES,
    STORES(GBUFFER_PLANES)},
   {"a resolve to the image", resolve, .left = 1},
};

struct ops {
   uint8_t bg[HK_MAX_RTS], eot[HK_MAX_RTS];
   uint8_t bg_partial[HK_MAX_RTS], eot_partial[HK_MAX_RTS];
   struct agx_zls_control_packed zls_partial;
   bool z_load, s_load, z_store, s_store;
};

/* The place of a stream in the command buffer, from 1, or 0 for none. */
struct footprint {
   struct hk_sync_footprint fp;
   uintptr_t first, last;
};

#define MAX_STREAMS    16
#define MAX_FOOTPRINTS 32
struct recording {
   VkCommandBuffer cb;
   unsigned count, renders;
   enum hk_cs_type type[MAX_STREAMS];
   struct ops ops[MAX_STREAMS];
   struct hk_sync_stream sync[MAX_STREAMS];
   struct hk_sync_resolved waits[MAX_STREAMS];
   /* What each pass tells later ones about its attachments. */
   unsigned footprint_count;
   struct footprint footprints[MAX_FOOTPRINTS];
   unsigned loads, stores;
   uint64_t load_B, store_B;
};

#define OP_LOAD  2
#define OP_STORE 3

static struct hk_cs *
stream_index(const struct hk_cmd_buffer *cmd, const struct hk_cs *cs)
{
   if (!cs)
      return NULL;
   uintptr_t i = 1;
   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (it == cs)
         return (struct hk_cs *)i;
      ++i;
   }
   return (struct hk_cs *)UINTPTR_MAX;
}

/* Entries past the count hold whatever was there before. */
static void
save_att_list(struct hk_sync_att_list *list)
{
   const struct hk_sync_att_list all = *list;
   memset(list, 0, sizeof(*list));
   list->count = all.count;
   for (unsigned i = 0; i < all.count; ++i) {
      list->refs[i].image = all.refs[i].image;
      list->refs[i].level = all.refs[i].level;
      list->refs[i].layer0 = all.refs[i].layer0;
      list->refs[i].layer1 = all.refs[i].layer1;
      list->refs[i].aspects = all.refs[i].aspects;
   }
}

/* What the stream waits for, with streams named by their position. */
static void
save_sync(struct hk_sync_stream *out, const struct hk_cmd_buffer *cmd,
          const struct hk_cs *cs)
{
   memcpy(out, &cs->sync, sizeof(*out));
   memset(&out->resolved, 0, sizeof(out->resolved));
   save_att_list(&out->written_atts);
   save_att_list(&out->excl_atts);
   out->prev_mem = stream_index(cmd, out->prev_mem);
   out->att_barrier_fallback = stream_index(cmd, out->att_barrier_fallback);
   out->frag_cdm_covered = stream_index(cmd, out->frag_cdm_covered);
   out->ta_cdm_covered = stream_index(cmd, out->ta_cdm_covered);
   out->frag_vdm_mem_covered = stream_index(cmd, out->frag_vdm_mem_covered);
   for (unsigned i = 0; i < HK_SYNC_NUM_SQ; ++i) {
      out->dep[i].cut = stream_index(cmd, out->dep[i].cut);
      out->dep_ta[i].cut = stream_index(cmd, out->dep_ta[i].cut);
      out->skip_fallback[i] = stream_index(cmd, out->skip_fallback[i]);
   }
}

static void
save_ops(struct recording *r, struct ops *ops, const struct hk_cs *cs)
{
   const uint64_t pixels =
      (uint64_t)cs->cr.width * cs->cr.height * MAX2(cs->tib.nr_samples, 1);
   for (unsigned i = 0; i < HK_MAX_RTS; ++i) {
      ops->bg[i] = HK_FA_OP_HW(cs->cr.bg.main.anatomy_ops[i]);
      ops->eot[i] = HK_FA_OP_HW(cs->cr.eot.main.anatomy_ops[i]);
      ops->bg_partial[i] = HK_FA_OP_HW(cs->cr.bg.partial.anatomy_ops[i]);
      ops->eot_partial[i] = HK_FA_OP_HW(cs->cr.eot.partial.anatomy_ops[i]);
      const uint64_t size =
         pixels * (cs->tib.logical_format[i] == PIPE_FORMAT_NONE
                      ? 0
                      : util_format_get_blocksize(cs->tib.logical_format[i]));
      if (ops->bg[i] == OP_LOAD) {
         r->loads++;
         r->load_B += size;
      }
      if (ops->eot[i] == OP_STORE) {
         r->stores++;
         r->store_B += size;
      }
   }
   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
   ops->z_load = zls.z_load;
   ops->s_load = zls.s_load;
   ops->z_store = zls.z_store;
   ops->s_store = zls.s_store;
   ops->zls_partial = cs->cr.zls_control_partial;
   const unsigned z_B = zls.z_format == AGX_ZLS_FORMAT_32F ? 4 : 2;
   r->loads += ops->z_load + ops->s_load;
   r->stores += ops->z_store + ops->s_store;
   r->load_B += pixels * (ops->z_load * z_B + ops->s_load);
   r->store_B += pixels * (ops->z_store * z_B + ops->s_store);
}

static VkCommandBuffer
begin_commands(void)
{
   VkCommandBuffer cb;
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   return cb;
}

/* Ends and submits the command buffer, and saves its streams. */
static void
finish(struct recording *r, VkCommandBuffer cb)
{
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   *r = (struct recording){.cb = cb};
   util_dynarray_foreach(&cmd->sync_pass_records, struct hk_sync_pass_record,
                         rec) {
      CHECK(r->footprint_count < MAX_FOOTPRINTS);
      r->footprints[r->footprint_count++] = (struct footprint){
         .fp = rec->fp,
         .first = (uintptr_t)stream_index(cmd, rec->first),
         .last = (uintptr_t)stream_index(cmd, rec->last),
      };
   }
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      CHECK(r->count < MAX_STREAMS);
      r->type[r->count] = cs->type;
      save_sync(&r->sync[r->count], cmd, cs);
      if (cs->type == HK_CS_VDM) {
         r->renders++;
         save_ops(r, &r->ops[r->count], cs);
      }
      r->count++;
   }

   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   };
   CHECK(PROC(QueueSubmit)(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(PROC(QueueWaitIdle)(queue) == VK_SUCCESS);
   unsigned i = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node)
      r->waits[i++] = cs->sync.resolved;
}

static void
record(struct recording *r, const struct scene *s, bool with_list)
{
   VkCommandBuffer cb = begin_commands();
   tracking = with_list;
   no_source = s->no_source;
   if (s->record) {
      s->record(cb);
   } else {
      if (s->before)
         s->before(cb);
      discard(cb, GBUFFER_MASK);
      if (s->between)
         s->between(cb);
      PASS(cb, .mask = GBUFFER_MASK, .load = LOAD);
   }
   finish(r, cb);
}

/* A load that is left out counts for the passes after it, as if it were
 * there. */
static void
compare_footprints(const struct recording *a, const struct recording *b)
{
   CHECK(a->footprint_count && a->footprint_count == b->footprint_count);
   for (unsigned i = 0; i < a->footprint_count; ++i) {
      const struct footprint *x = &a->footprints[i], *y = &b->footprints[i];
      CHECK(x->first == y->first && x->last == y->last);
#define SAME(field) CHECK(x->fp.field == y->fp.field)
      SAME(preserve);
      SAME(partial);
      SAME(va_exact);
      SAME(war_eligible);
      SAME(shader_read_layout);
      SAME(image);
      SAME(level);
      SAME(layer0);
      SAME(layer1);
      SAME(cx0);
      SAME(cx1);
      SAME(cy0);
      SAME(cy1);
      SAME(va_start);
      SAME(va_end);
      SAME(sub_va_start);
      SAME(sub_va_end);
      SAME(meta_va_start);
      SAME(meta_va_end);
#undef SAME
   }
}

/* Checks that the recordings differ only in loads, and returns how many `b`
 * has less. */
static unsigned
compare(const struct recording *a, const struct recording *b)
{
   unsigned dropped = 0;
   CHECK(a->count == b->count && a->renders == b->renders);
   compare_footprints(a, b);
   for (unsigned i = 0; i < a->count; ++i) {
      CHECK(a->type[i] == b->type[i]);
      CHECK(!memcmp(&a->sync[i], &b->sync[i], sizeof(a->sync[i])));

      const struct hk_sync_resolved *wa = &a->waits[i], *wb = &b->waits[i];
      CHECK(!memcmp(wa->barrier, wb->barrier, sizeof(wa->barrier)));
      CHECK(!memcmp(wa->barrier_ta, wb->barrier_ta, sizeof(wa->barrier_ta)));
      CHECK(wa->ta_split == wb->ta_split);
      if (a->type[i] != HK_CS_VDM)
         continue;

      const struct ops *oa = &a->ops[i], *ob = &b->ops[i];
      CHECK(!memcmp(oa->eot, ob->eot, sizeof(oa->eot)));
      CHECK(!memcmp(oa->bg_partial, ob->bg_partial, sizeof(oa->bg_partial)));
      CHECK(!memcmp(oa->eot_partial, ob->eot_partial, sizeof(oa->eot_partial)));
      CHECK(
         !memcmp(&oa->zls_partial, &ob->zls_partial, sizeof(oa->zls_partial)));
      CHECK(oa->z_store == ob->z_store && oa->s_store == ob->s_store);
      for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
         if (oa->bg[rt] == ob->bg[rt])
            continue;
         CHECK(oa->bg[rt] == OP_LOAD && ob->bg[rt] != OP_LOAD);
         dropped++;
      }
      CHECK(oa->z_load >= ob->z_load && oa->s_load >= ob->s_load);
      dropped += oa->z_load - ob->z_load + oa->s_load - ob->s_load;
   }
   return dropped;
}

static void
set_presentable(unsigned mask, bool presentable)
{
   u_foreach_bit(i, mask)
      hk_image_from_handle(images[i].image)->swapchain_memory = presentable;
}

static const struct hk_sync_resolved *
last_render(const struct recording *r)
{
   for (unsigned i = r->count; i > 0; --i) {
      if (r->type[i - 1] == HK_CS_VDM)
         return &r->waits[i - 1];
   }
   return NULL;
}

static void
print(const char *name, const struct recording *a, const struct recording *b)
{
   printf("ok   %-40s %u renders, loads %2u (%6.1f MiB) -> %2u (%6.1f MiB), "
          "stores %2u (%6.1f MiB) -> %2u (%6.1f MiB)\n",
          name, b->renders, a->loads, a->load_B / 1048576.0, b->loads,
          b->load_B / 1048576.0, a->stores, a->store_B / 1048576.0, b->stores,
          b->store_B / 1048576.0);
}

static void
check(const struct scene *s)
{
   struct recording earlier, without, with;
   context = s->name;
   set_presentable(s->presentable, true);
   /* A submission also waits for the ones before it: let both follow the same
    * one. */
   record(&earlier, s, false);
   record(&without, s, false);
   record(&with, s, true);
   set_presentable(s->presentable, false);

   const unsigned dropped = compare(&without, &with);
   print(s->name, &without, &with);
   CHECK(without.loads - with.loads == dropped);
   if ((s->may_merge && !without.loads) ||
       (s->may_work && without.loads == GBUFFER_PLANES)) {
      CHECK(!dropped);
   } else {
      CHECK(dropped == s->dropped);
      CHECK(with.loads == s->left);
   }
   if (s->stores_plus_1)
      CHECK(with.stores == s->stores_plus_1 - 1u);
   if (s->waits) {
      const struct hk_sync_resolved *w = last_render(&with);
      CHECK(w->barrier[HK_SYNC_VDM] != DRM_ASAHI_BARRIER_NONE);
      CHECK(w->barrier_ta[HK_SYNC_VDM] != DRM_ASAHI_BARRIER_NONE);
   }

   PROC(FreeCommandBuffers)(device, pool, 1, &earlier.cb);
   PROC(FreeCommandBuffers)(device, pool, 1, &without.cb);
   PROC(FreeCommandBuffers)(device, pool, 1, &with.cb);
}

/* Colour attachments that a pass stores and nothing wrote, next to one that is
 * drawn. */
static void
check_untouched(void)
{
   static const struct {
      const char *name;
      void (*record)(VkCommandBuffer cb);
      unsigned presentable, loads, stores;
   } cases[] = {
      {"untouched, contents not needed", untouched_dont_care, 0, 0, 1},
      {"untouched, loaded", untouched_load, 0, 1, 1},
      {"untouched, loaded after a transition", untouched_discarded, 0, 0, 1},
      {"untouched, one presentable", untouched_dont_care, BITFIELD_BIT(LIGHT),
       0, 2},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct recording r;
      context = cases[i].name;
      set_presentable(cases[i].presentable, true);
      record(&r, &(struct scene){.record = cases[i].record}, true);
      set_presentable(cases[i].presentable, false);
      printf("ok   %-40s %u renders, loads %u, stores %u (%.1f MiB)\n", context,
             r.renders, r.loads, r.stores, r.store_B / 1048576.0);
      CHECK(r.renders == 1 && r.loads == cases[i].loads &&
            r.stores == cases[i].stores);
      PROC(FreeCommandBuffers)(device, pool, 1, &r.cb);
   }

   /* The pass that draws them stores them all, in a render of its own or in
    * the first one: leaving out the stores must not keep the passes apart. */
   static const struct {
      const char *name;
      void (*record)(VkCommandBuffer cb);
      unsigned planes, drawn_first;
   } drawn[] = {
      {"untouched, then drawn", untouched_then_drawn, NUM_COLORS, 1},
      {"untouched in a prepass, then drawn", prepass_then_drawn, GBUFFER_PLANES,
       2},
   };
   unsigned renders = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(drawn); ++i) {
      const unsigned planes = drawn[i].planes;
      struct recording r;
      context = drawn[i].name;
      record(&r, &(struct scene){.record = drawn[i].record}, true);
      printf("ok   %-40s %u renders, loads %u, stores %u\n", context, r.renders,
             r.loads, r.stores);
      if (r.renders == 1)
         CHECK(r.loads == 0 && r.stores == planes);
      else
         CHECK(r.loads == planes && r.stores == planes + drawn[i].drawn_first);
      CHECK(i == 0 || r.renders == renders);
      renders = r.renders;
      PROC(FreeCommandBuffers)(device, pool, 1, &r.cb);
   }
}

static const struct hk_cs *
only_render(VkCommandBuffer cb)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const struct hk_cs *found = NULL;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM) {
         CHECK(!found);
         found = cs;
      }
   }
   CHECK(found);
   return found;
}

/* Command buffers that each render to the same attachments: whether the
 * submission may run the second pass in the tiles of the first one does not
 * depend on the list. */
static void
check_packing(void)
{
   context = "packing";
   struct recording first, second[2];
   VkCommandBuffer cb = begin_commands();
   tracking = true;
   PASS(cb, .mask = GBUFFER_MASK, .load = CLEAR);
   finish(&first, cb);
   for (unsigned i = 0; i < ARRAY_SIZE(second); ++i)
      record(&second[i], &(struct scene){0}, i != 0);
   const char *why[2];
   for (unsigned i = 0; i < ARRAY_SIZE(second); ++i) {
      why[i] = hk_render_pack_streams_match(only_render(first.cb),
                                            only_render(second[i].cb));
   }
   printf("ok   %-40s %s -> %s\n", context, why[0] ? why[0] : "match",
          why[1] ? why[1] : "match");
   CHECK(!why[0] == !why[1]);
   PROC(FreeCommandBuffers)(device, pool, 1, &first.cb);
   for (unsigned i = 0; i < ARRAY_SIZE(second); ++i)
      PROC(FreeCommandBuffers)(device, pool, 1, &second[i].cb);
}

/* Depth and stencil that the pass only reads keep their load op, which tells a
 * barrier in the pass that nothing writes them. */
static void
check_read_only(void)
{
   static const struct {
      VkImageLayout layout;
      VkImageAspectFlags dropped;
   } cases[] = {
      {VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
       VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT},
      {VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, 0},
      {VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
       VK_IMAGE_ASPECT_STENCIL_BIT},
      {VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
       VK_IMAGE_ASPECT_DEPTH_BIT},
   };
   context = "read-only depth and stencil";
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      VkCommandBuffer cb = begin_commands();
      transition(cb, BITFIELD_BIT(DEPTH), VK_IMAGE_LAYOUT_UNDEFINED,
                 cases[i].layout);
      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = images[DEPTH].views[0][0],
         .imageLayout = cases[i].layout,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea.extent = {WIDTH, HEIGHT},
         .layerCount = 1,
         .pDepthAttachment = &att,
         .pStencilAttachment = &att,
      };
      struct hk_undef_rendering undef;
      const VkRenderingInfo *used = hk_undef_contents_begin_rendering(
         hk_cmd_buffer_from_handle(cb), &info, &undef);
      CHECK(undef.zs_aspects == cases[i].dropped);
      CHECK((used == &info) == !cases[i].dropped);
      CHECK(used->pDepthAttachment->loadOp ==
            (cases[i].dropped & VK_IMAGE_ASPECT_DEPTH_BIT ? DONT_CARE : LOAD));
      CHECK(
         used->pStencilAttachment->loadOp ==
         (cases[i].dropped & VK_IMAGE_ASPECT_STENCIL_BIT ? DONT_CARE : LOAD));
      /* The application's structures stay as they are. */
      CHECK(att.loadOp == LOAD && info.pDepthAttachment == &att);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
   printf("ok   %s\n", context);
}

/* Transitions in a command buffer that is reset before it renders. */
static void
check_reset(void)
{
   static const char *const names[] = {"begun again", "reset and begun again"};
   for (unsigned i = 0; i < ARRAY_SIZE(names); ++i) {
      context = names[i];
      struct recording r;
      VkCommandBuffer cb = begin_commands();
      discard(cb, GBUFFER_MASK);
      CHECK(hk_cmd_buffer_from_handle(cb)->undef_contents.count);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      if (i)
         CHECK(PROC(ResetCommandBuffer)(cb, 0) == VK_SUCCESS);
      const VkCommandBufferBeginInfo bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
      tracking = true;
      PASS(cb, .mask = GBUFFER_MASK, .load = LOAD);
      finish(&r, cb);
      printf("ok   %-40s %u renders, loads %u, stores %u\n", context, r.renders,
             r.loads, r.stores);
      CHECK(r.loads == GBUFFER_PLANES && r.stores == GBUFFER_PLANES);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
}

/* A clear of another image in the same memory, which the driver keeps until
 * the pass or records at once. */
static void
check_alias_clear(void)
{
   context = "a clear of an image in the same memory";
   struct recording r;
   VkCommandBuffer cb = begin_commands();
   const struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   tracking = true;
   transition(cb, BITFIELD_BIT(ALBEDO_ALIAS), VK_IMAGE_LAYOUT_UNDEFINED,
              VK_IMAGE_LAYOUT_GENERAL);
   discard(cb, BITFIELD_BIT(ALBEDO));
   CHECK(cmd->undef_contents.count == 2);
   clear_image(cb, ALBEDO_ALIAS);
   const unsigned kept = cmd->state.deferred_clear_count;
   CHECK(kept == agx_chip_agx3_path(dev->dev.chip));
   CHECK(cmd->undef_contents.count == 0);
   memory_barrier(cb);
   PASS(cb, .mask = BITFIELD_BIT(ALBEDO), .load = LOAD);
   finish(&r, cb);
   printf("ok   %-40s %s, loads %u\n", context, kept ? "kept" : "recorded",
          r.loads);
   CHECK(r.loads == 1);
   if (kept && agx_chip_raw_metadata_writes_stale(dev->dev.chip)) {
      /* Here a render clears compressed images, and the pass waits for it. */
      CHECK(r.renders == 2);
      CHECK(last_render(&r)->barrier[HK_SYNC_VDM] != DRM_ASAHI_BARRIER_NONE);
   } else {
      CHECK(r.renders == 1);
   }
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

/* Draws of a full screen, which the driver may run as a compute dispatch that
 * reads the target if the pass loads it (hk_fs2cs.h). */

enum shader {
   ONE_TARGET,
   ONE_TARGET_DISCARD,
   THREE_TARGETS,
   NUM_SHADERS,
};

static VkShaderModule vertex_module, fragment_modules[NUM_SHADERS];

static const struct draw {
   const char *name;
   unsigned mask;
   enum shader shader;
   /* Two triangles with indices, or one without. */
   bool quad;
   /* Runs as a dispatch on every chip if the pass does not load. */
   bool dispatch;
} draws[] = {
#define SMALL_1 BITFIELD_BIT(SMALL_A)
#define SMALL_3 (SMALL_1 | BITFIELD_BIT(SMALL_B) | BITFIELD_BIT(SMALL_C))
#define LARGE_1 BITFIELD_BIT(ALBEDO)
#define LARGE_3 (LARGE_1 | BITFIELD_BIT(EMISSIVE) | BITFIELD_BIT(NORMAL))
   {"small triangle", SMALL_1, ONE_TARGET, false, .dispatch = true},
   {"small quad", SMALL_1, ONE_TARGET, true, .dispatch = true},
   {"small triangle, discard", SMALL_1, ONE_TARGET_DISCARD, false},
   {"small quad, discard", SMALL_1, ONE_TARGET_DISCARD, true},
   {"small triangle, 3 of 3 targets", SMALL_3, THREE_TARGETS, false},
   {"small quad, 3 of 3 targets", SMALL_3, THREE_TARGETS, true},
   {"small triangle, 1 of 3 targets", SMALL_3, ONE_TARGET, false},
   {"small quad, 1 of 3 targets", SMALL_3, ONE_TARGET, true},
   {"small quad, discard, 1 of 3 targets", SMALL_3, ONE_TARGET_DISCARD, true},
   {"large triangle", LARGE_1, ONE_TARGET, false},
   {"large quad", LARGE_1, ONE_TARGET, true},
   {"large triangle, discard", LARGE_1, ONE_TARGET_DISCARD, false},
   {"large quad, 3 of 3 targets", LARGE_3, THREE_TARGETS, true},
   {"large quad, 1 of 3 targets", LARGE_3, ONE_TARGET, true},
   {"large quad, discard, 1 of 3 targets", LARGE_3, ONE_TARGET_DISCARD, true},
};

static unsigned
targets_written(const struct draw *d)
{
   return d->shader == THREE_TARGETS ? 3 : 1;
}

static VkPipeline
create_draw_pipeline(const struct draw *d)
{
   VkFormat formats[NUM_IMAGES];
   VkPipelineColorBlendAttachmentState blend[NUM_IMAGES] = {0};
   unsigned count = 0;
   const VkFormat depth_format = d->mask & BITFIELD_BIT(DEPTH)
                                    ? image_info[DEPTH].format
                                    : VK_FORMAT_UNDEFINED;
   u_foreach_bit(i, d->mask & ~BITFIELD_BIT(DEPTH)) {
      formats[count] = image_info[i].format;
      blend[count].colorWriteMask = count < targets_written(d) ? 0xf : 0;
      count++;
   }

   const float scale = d->quad ? 2 : 4;
   const VkSpecializationMapEntry entry = {.size = sizeof(scale)};
   const VkSpecializationInfo spec = {
      .mapEntryCount = 1,
      .pMapEntries = &entry,
      .dataSize = sizeof(scale),
      .pData = &scale,
   };
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vertex_module,
         .pName = "main",
         .pSpecializationInfo = &spec,
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fragment_modules[d->shader],
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = count,
      .pAttachments = blend,
   };
   static const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                           VK_DYNAMIC_STATE_SCISSOR};
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(states),
      .pDynamicStates = states,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = count,
      .pColorAttachmentFormats = formats,
      .depthAttachmentFormat = depth_format,
      .stencilAttachmentFormat = depth_format,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = depth_format ? &ds : NULL,
      .pColorBlendState = &cb,
      .pDynamicState = &dynamic,
      .layout = layout,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
}

/* The dispatches compiled so far that read their target. */
static unsigned
target_reads(void)
{
   unsigned count = 0;
   hash_table_foreach(dev->fs2cs.ht, he)
      count += ((const struct hk_fs2cs_key *)he->key)->needs_dst_read;
   return count;
}

/* An earlier pass on the targets, a transition that discards what it wrote,
 * the draw, and a pass that needs what it drew. Passes on other images keep
 * them apart. Returns the place of the draw's stream. */
static unsigned
record_draw(struct recording *r, const struct draw *d, VkPipeline p,
            bool with_list)
{
   VkCommandBuffer cb = begin_commands();
   const struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   tracking = with_list;
   no_source = false;
   PASS(cb, .mask = d->mask, .load = CLEAR);
   PASS(cb, .mask = BITFIELD_BIT(OTHER), .load = CLEAR);
   discard(cb, d->mask);
   const unsigned before = list_length(&cmd->control_streams);
   PASS(cb, .mask = d->mask, .load = LOAD, .draw = p, .indexed = d->quad);
   CHECK(list_length(&cmd->control_streams) == before + 1);
   PASS(cb, .mask = BITFIELD_BIT(RESOLVED), .load = CLEAR);
   transition(cb, d->mask, attachment_layout(ALBEDO),
              attachment_layout(ALBEDO));
   PASS(cb, .mask = d->mask, .load = LOAD);
   finish(r, cb);
   return before;
}

static unsigned
count_ops(const uint8_t *ops, uint8_t op)
{
   unsigned count = 0;
   for (unsigned i = 0; i < HK_MAX_RTS; ++i)
      count += ops[i] == op;
   return count;
}

/* Whether stream i waits for stream j, by itself or through a later one of the
 * same kind. */
static bool
waits_for(const struct recording *r, unsigned i, unsigned j)
{
   const enum hk_sync_sq sq =
      r->type[j] == HK_CS_CDM ? HK_SYNC_CDM : HK_SYNC_VDM;
   const uintptr_t cut = (uintptr_t)r->sync[i].dep[sq].cut;
   return j < i && cut > j && cut <= i &&
          r->waits[i].barrier[sq] != DRM_ASAHI_BARRIER_NONE;
}

static void
check_draw(const struct draw *d)
{
   const unsigned targets = util_bitcount(d->mask);
   struct recording earlier, with, without;
   context = d->name;
   u_foreach_bit(i, d->mask)
      CHECK(hk_image_from_handle(images[i].image)->planes[0].layout.compressed);

   /* With the list first: a dispatch that reads is then compiled only if the
    * list does not help. */
   VkPipeline p = create_draw_pipeline(d);
   const unsigned reads = target_reads();
   record_draw(&earlier, d, p, true);
   const unsigned draw = record_draw(&with, d, p, true);
   CHECK(target_reads() == reads);
   CHECK(record_draw(&without, d, p, false) == draw);
   const bool read = target_reads() != reads;

   const struct ops *ops = &with.ops[draw], *ops_without = &without.ops[draw];
   const bool dispatch = with.type[draw] == HK_CS_CDM;
   const bool dispatch_without = without.type[draw] == HK_CS_CDM;
   const unsigned loads_without = count_ops(ops_without->bg, OP_LOAD);
   printf("ok   %-40s ", d->name);
   if (dispatch_without)
      printf("dispatch%s", read ? " that reads" : "");
   else
      printf("render, loads %u", loads_without);
   if (dispatch)
      printf(" -> dispatch\n");
   else
      printf(" -> render, loads %u\n", count_ops(ops->bg, OP_LOAD));

   CHECK(dispatch || !d->dispatch);
   CHECK(dispatch || !dispatch_without);
   if (dispatch == dispatch_without)
      CHECK(compare(&without, &with) == loads_without);
   if (!dispatch) {
      CHECK(count_ops(ops->bg, OP_LOAD) == 0);
      CHECK(count_ops(ops->eot, OP_STORE) == targets_written(d));
      /* Without the list only a triangle that covers every pixel drops the
       * load, and a target that nothing writes needs none. */
      const bool covers = !d->quad && d->shader != ONE_TARGET_DISCARD;
      CHECK(loads_without == (covers ? 0 : targets_written(d)));
   }

   /* The draw waits for the pass whose contents it replaces, and the last pass
    * waits for the draw and loads what it left. */
   const unsigned last = with.count - 1;
   CHECK(with.type[last] == HK_CS_VDM);
   CHECK(waits_for(&with, draw, 0));
   CHECK(waits_for(&with, last, draw));
   CHECK(count_ops(with.ops[last].bg, OP_LOAD) == targets);

   PROC(FreeCommandBuffers)(device, pool, 1, &earlier.cb);
   PROC(FreeCommandBuffers)(device, pool, 1, &without.cb);
   PROC(FreeCommandBuffers)(device, pool, 1, &with.cb);
   PROC(DestroyPipeline)(device, p, NULL);
}

/* What the profiler shows for a colour of the last render. */
static void
check_shown(VkCommandBuffer cb, unsigned rt, const char *expected)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const struct hk_cs *last = NULL;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node)
      last = cs->type == HK_CS_VDM ? cs : last;
   CHECK(last);
   char shown[HK_FA_RT_OPS_SIZE];
   hk_frame_anatomy_format_rt_ops(shown, last->cr.bg.main.anatomy_ops[rt],
                                  last->cr.eot.main.anatomy_ops[rt]);
   if (strcmp(shown, expected))
      fprintf(stderr, "%s: shows %s, not %s\n", context, shown, expected);
   CHECK(!strcmp(shown, expected));
}

/* The profiler shows the load and store ops of the application, also where the
 * driver built the background program with others. The store in the tile
 * programs follows the store op. */
static void
check_shown_ops(void)
{
   struct recording r;
   tracking = true;

   /* A depth prepass without colours, then a pass that clears one. If a chip
    * continues the prepass, a draw clears the colour, because the draws before
    * it may have skipped the background program. */
   static const struct {
      const char *name;
      VkAttachmentStoreOp store;
      const char *continued, *alone;
   } cases[] = {
      {"clear after a prepass, stored", VK_ATTACHMENT_STORE_OP_STORE, "-S:CS",
       "CS:CS"},
      {"clear after a prepass, not needed", VK_ATTACHMENT_STORE_OP_DONT_CARE,
       "--:CD", "C-:CD"},
      {"clear after a prepass, store op none", VK_ATTACHMENT_STORE_OP_NONE,
       "--:CN", "C-:CN"},
   };
   VkPipeline prepass = create_draw_pipeline(&(struct draw){
      .mask = BITFIELD_BIT(DEPTH), .shader = ONE_TARGET_DISCARD});
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      context = cases[i].name;
      VkCommandBuffer cb = begin_commands();
      PASS(cb, .mask = BITFIELD_BIT(DEPTH), .load = CLEAR, .draw = prepass);
      const VkMemoryBarrier2 depth = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      };
      PROC(CmdPipelineBarrier2)(cb,
                                &(VkDependencyInfo){
                                   .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                   .memoryBarrierCount = 1,
                                   .pMemoryBarriers = &depth,
                                });
      PASS(cb, .mask = BITFIELD_BIT(ALBEDO) | BITFIELD_BIT(DEPTH),
           .load = LOAD, .clear = BITFIELD_BIT(ALBEDO),
           .color_store = cases[i].store, .untouched = BITFIELD_BIT(DEPTH));
      finish(&r, cb);
      printf("ok   %-40s %u renders, stores %u\n", context, r.renders,
             r.stores);
      if (dev->dev.chip == AGX_CHIP_G17P)
         CHECK(r.renders == 1);
      check_shown(cb, 0, r.renders == 1 ? cases[i].continued : cases[i].alone);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
   PROC(DestroyPipeline)(device, prepass, NULL);

   /* The first draw covers the target, so the driver leaves out the load. */
   context = "load under a full-screen draw";
   VkPipeline full = create_draw_pipeline(
      &(struct draw){.mask = LARGE_1, .shader = ONE_TARGET});
   VkCommandBuffer cb = begin_commands();
   PASS(cb, .mask = LARGE_1, .load = LOAD, .draw = full);
   finish(&r, cb);
   check_shown(cb, 0, "-S:LS");
   printf("ok   %s\n", context);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   PROC(DestroyPipeline)(device, full, NULL);

   /* It leaves out both for a colour that nothing touches. */
   context = "load and store of an untouched colour";
   record(&r, &(struct scene){.record = untouched_load}, true);
   check_shown(r.cb, 0, "LS:LS");
   check_shown(r.cb, 1, "--:LS");
   printf("ok   %s\n", context);
   PROC(FreeCommandBuffers)(device, pool, 1, &r.cb);
}

/* The list itself. */
static void
check_list(void)
{
   context = "list";
   const struct hk_image *a = (const struct hk_image *)8;
   const struct hk_image *b = (const struct hk_image *)16;
   struct hk_undef_contents u = {0};
   const struct hk_undef_range whole = {a, VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0,
                                        6};
   struct hk_undef_range r = whole;

   CHECK(!hk_undef_contents_covers(&u, &whole));
   hk_undef_contents_add(&u, &whole);
   CHECK(u.count == 1 && hk_undef_contents_covers(&u, &whole));
   r.first_level = 2, r.first_layer = 5;
   CHECK(hk_undef_contents_covers(&u, &r));
   hk_undef_contents_add(&u, &r);
   CHECK(u.count == 1);
   r = whole, r.end_level = 5;
   CHECK(!hk_undef_contents_covers(&u, &r));
   r = whole, r.end_layer = 7;
   CHECK(!hk_undef_contents_covers(&u, &r));
   r = whole, r.image = b;
   CHECK(!hk_undef_contents_covers(&u, &r));
   r = whole, r.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
   CHECK(!hk_undef_contents_covers(&u, &r));
   r = whole, r.aspects = 0;
   CHECK(!hk_undef_contents_covers(&u, &r));
   r = whole, r.first_layer = r.end_layer;
   CHECK(!hk_undef_contents_covers(&u, &r));

   /* Adjacent levels, layers, and aspects coalesce losslessly. */
   u.count = 0;
   r = whole, r.end_level = 2;
   hk_undef_contents_add(&u, &r);
   r = whole, r.first_level = 2;
   hk_undef_contents_add(&u, &r);
   CHECK(u.count == 1 && hk_undef_contents_covers(&u, &whole));

   /* Out-of-order bridging across layers collapses to one entry. */
   u.count = 0;
   r = whole, r.first_layer = 0, r.end_layer = 2;
   hk_undef_contents_add(&u, &r);
   r = whole, r.first_layer = 4, r.end_layer = 6;
   hk_undef_contents_add(&u, &r);
   CHECK(u.count == 2 && !hk_undef_contents_covers(&u, &whole));
   r = whole, r.first_layer = 2, r.end_layer = 4;
   hk_undef_contents_add(&u, &r);
   CHECK(u.count == 1 && hk_undef_contents_covers(&u, &whole));

   /* Split depth and stencil aspects coalesce on the same subresources. */
   u.count = 0;
   const struct hk_undef_range ds = {
      a, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 2, 0, 2};
   r = ds, r.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
   hk_undef_contents_add(&u, &r);
   r = ds, r.aspects = VK_IMAGE_ASPECT_STENCIL_BIT;
   hk_undef_contents_add(&u, &r);
   CHECK(u.count == 1 && hk_undef_contents_covers(&u, &ds));

   /* Non-coalesceable multi-range coverings still report exact coverage. */
   u.count = 0;
   hk_undef_contents_add(
      &u, &(struct hk_undef_range){a, VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1});
   hk_undef_contents_add(
      &u, &(struct hk_undef_range){a, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1, 2});
   CHECK(u.count == 2);
   CHECK(hk_undef_contents_covers(
      &u, &(struct hk_undef_range){a, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2}));
   CHECK(!hk_undef_contents_covers(
      &u, &(struct hk_undef_range){a, VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 2}));

   /* A full list of disjoint entries keeps what it has and forgets new
    * disjoint ones, while still allowing subsumption/coalescing. */
   u.count = 0;
   for (uint32_t i = 0; i < HK_UNDEF_CONTENTS_RANGES + 4; ++i) {
      hk_undef_contents_add(
         &u, &(struct hk_undef_range){a, VK_IMAGE_ASPECT_COLOR_BIT, i * 2,
                                      i * 2 + 1, 0, 1});
   }
   CHECK(u.count == HK_UNDEF_CONTENTS_RANGES);
   for (uint32_t i = 0; i < HK_UNDEF_CONTENTS_RANGES + 4; ++i) {
      CHECK(hk_undef_contents_covers(
               &u, &(struct hk_undef_range){a, VK_IMAGE_ASPECT_COLOR_BIT, i * 2,
                                            i * 2 + 1, 0, 1}) ==
            (i < HK_UNDEF_CONTENTS_RANGES));
   }
   hk_undef_contents_add(
      &u, &(struct hk_undef_range){a, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                   HK_UNDEF_CONTENTS_RANGES * 2, 0, 1});
   CHECK(u.count == 1 &&
         hk_undef_contents_covers(
            &u, &(struct hk_undef_range){a, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                         HK_UNDEF_CONTENTS_RANGES * 2, 0, 1}));
   printf("ok   %s\n", context);
}

static VkDeviceMemory
allocate(const VkMemoryRequirements *req)
{
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &memory) == VK_SUCCESS);
   return memory;
}

static void
create_images(VkImageCreateFlags flags)
{
   for (enum image i = 0; i < NUM_IMAGES; ++i) {
      const VkExtent2D extent = image_extent(i);
      const bool volume = image_info[i].type == VK_IMAGE_TYPE_3D;
      const VkImageCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags =
            flags | (volume ? VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT : 0),
         .imageType = image_info[i].type,
         .format = image_info[i].format,
         .extent = {extent.width, extent.height, image_info[i].depth},
         .mipLevels = image_info[i].levels,
         .arrayLayers = image_info[i].layers,
         .samples = image_info[i].samples,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = (i == DEPTH ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                              : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      CHECK(PROC(CreateImage)(device, &info, NULL, &images[i].image) ==
            VK_SUCCESS);
      VkMemoryRequirements req;
      PROC(GetImageMemoryRequirements)(device, images[i].image, &req);
      images[i].memory =
         i == ALBEDO_ALIAS ? images[ALBEDO].memory : allocate(&req);
      CHECK(PROC(BindImageMemory)(device, images[i].image, images[i].memory,
                                  0) == VK_SUCCESS);
      for (unsigned level = 0; level < image_info[i].levels; ++level) {
         for (unsigned layer = 0; layer < image_info[i].layers; ++layer) {
            const VkImageViewCreateInfo view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .image = images[i].image,
               .viewType = VK_IMAGE_VIEW_TYPE_2D,
               .format = image_info[i].format,
               .subresourceRange = {image_aspects(i), level, 1, layer, 1},
            };
            CHECK(PROC(CreateImageView)(device, &view_info, NULL,
                                        &images[i].views[level][layer]) ==
                  VK_SUCCESS);
         }
         if (image_info[i].layers > 1) {
            const VkImageViewCreateInfo view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .image = images[i].image,
               .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
               .format = image_info[i].format,
               .subresourceRange = {image_aspects(i), level, 1, 0,
                                    image_info[i].layers},
            };
            CHECK(PROC(CreateImageView)(device, &view_info, NULL,
                                        &images[i].array_views[level]) ==
                  VK_SUCCESS);
         }
      }
   }
}

static VkBuffer
create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
              VkDeviceMemory *memory)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
   };
   VkBuffer b;
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &b) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, b, &req);
   *memory = allocate(&req);
   CHECK(PROC(BindBufferMemory)(device, b, *memory, 0) == VK_SUCCESS);
   return b;
}

static VkShaderModule
create_module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &info, NULL, &module) == VK_SUCCESS);
   return module;
}
#define MODULE(code) create_module(code, sizeof(code))

static void
destroy_images(void)
{
   for (enum image i = 0; i < NUM_IMAGES; ++i) {
      for (unsigned level = 0; level < image_info[i].levels; ++level) {
         for (unsigned layer = 0; layer < image_info[i].layers; ++layer)
            PROC(DestroyImageView)(device, images[i].views[level][layer], NULL);
         if (image_info[i].layers > 1)
            PROC(DestroyImageView)(device, images[i].array_views[level], NULL);
      }
      PROC(DestroyImage)(device, images[i].image, NULL);
      if (i != ALBEDO_ALIAS)
         PROC(FreeMemory)(device, images[i].memory, NULL);
   }
}

int
main(void)
{
   /* Keep what was printed if the driver crashes. */
   setvbuf(stdout, NULL, _IOLBF, 0);

   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .separateDepthStencilLayouts = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f12,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   PROC(GetDeviceQueue)(device, 0, 0, &queue);
   /* The programs carry what they load and store only for the profiler. */
   CHECK(dev->frame_anatomy);

   VkDeviceMemory buffer_memory, index_memory;
   buffer = create_buffer(256 * 1024,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          &buffer_memory);
   static const uint16_t indices[] = {0, 1, 2, 2, 1, 3};
   index_buffer = create_buffer(sizeof(indices),
                                VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &index_memory);
   void *map;
   CHECK(PROC(MapMemory)(device, index_memory, 0, VK_WHOLE_SIZE, 0, &map) ==
         VK_SUCCESS);
   memcpy(map, indices, sizeof(indices));
   PROC(UnmapMemory)(device, index_memory);

   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayout set_layout;
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_layout_info, NULL,
                                         &set_layout) == VK_SUCCESS);
   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                           1};
   const VkDescriptorPoolCreateInfo set_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool set_pool;
   CHECK(PROC(CreateDescriptorPool)(device, &set_pool_info, NULL, &set_pool) ==
         VK_SUCCESS);
   const VkDescriptorSetAllocateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = set_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(PROC(AllocateDescriptorSets)(device, &set_info, &set) == VK_SUCCESS);
   const VkDescriptorBufferInfo range = {buffer, 0, VK_WHOLE_SIZE};
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &range,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);
   const VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkShaderModule module = MODULE(packtest_mix);
   vertex_module = MODULE(hk_undef_load_vert);
   fragment_modules[ONE_TARGET] = MODULE(hk_undef_load_frag);
   fragment_modules[ONE_TARGET_DISCARD] = MODULE(hk_undef_load_discard_frag);
   fragment_modules[THREE_TARGETS] = MODULE(hk_undef_load_three_targets_frag);
   const VkComputePipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = module,
            .pName = "main",
         },
      .layout = layout,
   };
   CHECK(PROC(CreateComputePipelines)(device, VK_NULL_HANDLE, 1, &pipeline_info,
                                      NULL, &pipeline) == VK_SUCCESS);

   const VkEventCreateInfo event_info = {
      .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
   };
   CHECK(PROC(CreateEvent)(device, &event_info, NULL, &event) == VK_SUCCESS);
   CHECK(PROC(SetEvent)(device, event) == VK_SUCCESS);
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   printf("%s, %ux%u, sizes without compression\n",
          agx_chip_name(dev->dev.chip), WIDTH, HEIGHT);
   check_list();
   static const VkImageCreateFlags flags[] = {0, VK_IMAGE_CREATE_ALIAS_BIT};
   for (unsigned i = 0; i < ARRAY_SIZE(flags); ++i) {
      printf("%s memory\n", flags[i] ? "aliased" : "own");
      create_images(flags[i]);
      for (unsigned j = 0; j < ARRAY_SIZE(scenes); ++j)
         check(&scenes[j]);
      check_untouched();
      check_read_only();
      check_packing();
      check_reset();
      if (flags[i] & VK_IMAGE_CREATE_ALIAS_BIT)
         check_alias_clear();
      for (unsigned j = 0; j < ARRAY_SIZE(draws); ++j)
         check_draw(&draws[j]);
      if (!flags[i])
         check_shown_ops();
      destroy_images();
   }

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyEvent)(device, event, NULL);
   PROC(DestroyPipeline)(device, pipeline, NULL);
   PROC(DestroyShaderModule)(device, module, NULL);
   PROC(DestroyShaderModule)(device, vertex_module, NULL);
   for (unsigned i = 0; i < NUM_SHADERS; ++i)
      PROC(DestroyShaderModule)(device, fragment_modules[i], NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   PROC(DestroyBuffer)(device, index_buffer, NULL);
   PROC(FreeMemory)(device, index_memory, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return 0;
}
