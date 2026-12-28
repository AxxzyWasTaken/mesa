/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * vkCmdClearColorImage in one command buffer, and a pass that loads the image
 * in a later one of the same submission (run under the no-op DRM shim, one run
 * per chip).
 *
 * Nothing in the first command buffer can take the clear, so it is a fill. The
 * tiles of the pass can start from the value the fill left (hk_cclear.h) if
 * nothing may have written the image in between and the pass covers all of it.
 * In any other case the pass has to load.
 *
 * Every case checks that the fill is there, and that the program the pass was
 * recorded with still loads, because later submissions may need it.
 */
#include "hk_cclear.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_frame_anatomy.h"
#include "hk_image.h"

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
static VkQueue queue;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

#define SIZE 256

#define COLOR   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
#define COMPUTE VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
#define XFER    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT

/* STORAGE: a shader can write it. ATTACHMENT: only renders and transfers.
 * COMPRESSED: like that, but the driver compresses it, unlike the others. */
enum { STORAGE, ATTACHMENT, OTHER, COMPRESSED, NUM_IMAGES };
static const char *const image_name[NUM_IMAGES] = {
   "storage image", "attachment image", "other image", "compressed image"};
static VkImage images[NUM_IMAGES];
static VkDeviceMemory memory[NUM_IMAGES + 1];
static VkImageView views[NUM_IMAGES];
static VkBuffer buffer;
static VkDeviceAddress address;
static VkCommandPool pool;
static VkEvent event;
static VkPipelineLayout layout;
static VkPipeline pipeline;

/* layout(buffer_reference, std430) buffer Words { uint v[]; };
 * layout(push_constant) uniform Push { Words words; };
 * void main() { words.v[0] = 1; } */
static const uint32_t compute_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x00000015, 0x00000000, 0x00020011,
   0x00000001, 0x00020011, 0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47,
   0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001,
   0x0006000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c,
   0x00060010, 0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001,
   0x00030047, 0x00000007, 0x00000002, 0x00050048, 0x00000007, 0x00000000,
   0x00000023, 0x00000000, 0x00040047, 0x00000009, 0x00000006, 0x00000004,
   0x00030047, 0x0000000a, 0x00000002, 0x00050048, 0x0000000a, 0x00000000,
   0x00000023, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
   0x00000002, 0x00030027, 0x00000006, 0x000014e5, 0x0003001e, 0x00000007,
   0x00000006, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0003001d,
   0x00000009, 0x00000008, 0x0003001e, 0x0000000a, 0x00000009, 0x00040020,
   0x00000006, 0x000014e5, 0x0000000a, 0x00040020, 0x0000000b, 0x00000009,
   0x00000007, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000009, 0x00040015,
   0x0000000d, 0x00000020, 0x00000001, 0x0004002b, 0x0000000d, 0x0000000e,
   0x00000000, 0x00040020, 0x0000000f, 0x00000009, 0x00000006, 0x0004002b,
   0x00000008, 0x00000012, 0x00000001, 0x00040020, 0x00000013, 0x000014e5,
   0x00000008, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
   0x000200f8, 0x00000005, 0x00050041, 0x0000000f, 0x00000010, 0x0000000c,
   0x0000000e, 0x0004003d, 0x00000006, 0x00000011, 0x00000010, 0x00060041,
   0x00000013, 0x00000014, 0x00000011, 0x0000000e, 0x0000000e, 0x0005003e,
   0x00000014, 0x00000012, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
};

static VkDeviceMemory
allocate(const VkMemoryRequirements *req)
{
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   VkDeviceMemory mem;
   CHECK(PROC(AllocateMemory)(device, &info, NULL, &mem) == VK_SUCCESS);
   return mem;
}

static void
create_image(unsigned i, VkImageUsageFlags usage)
{
   /* Chips differ in which of these images they compress. */
   if (i != COMPRESSED)
      dev->dev.debug |= AGX_DBG_NOCOMPRESS;
   const VkFormat format = VK_FORMAT_R32_UINT;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &images[i]) == VK_SUCCESS);
   dev->dev.debug &= ~AGX_DBG_NOCOMPRESS;
   VK_FROM_HANDLE(hk_image, image, images[i]);
   CHECK(image->planes[0].layout.compressed == (i == COMPRESSED));

   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, images[i], &req);
   memory[i] = allocate(&req);
   CHECK(PROC(BindImageMemory)(device, images[i], memory[i], 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = images[i],
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &views[i]) == VK_SUCCESS);
}

static void
destroy_image(unsigned i)
{
   PROC(DestroyImageView)(device, views[i], NULL);
   PROC(DestroyImage)(device, images[i], NULL);
   PROC(FreeMemory)(device, memory[i], NULL);
}

static VkCommandBuffer
begin(void)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &info) == VK_SUCCESS);
   return cb;
}

static VkCommandBuffer
end(VkCommandBuffer cb)
{
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   return cb;
}

static void
barrier(VkCommandBuffer cb, VkPipelineStageFlags2 src,
        VkPipelineStageFlags2 dst)
{
   /* A clear can only wait for a pass if nothing else may see it. */
   const VkAccessFlags2 dst_access =
      dst == COLOR ? VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                   : VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkMemoryBarrier2 mem = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = dst,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mem,
   };
   PROC(CmdPipelineBarrier2)(cb, &info);
}

static void
clear(VkCommandBuffer cb, unsigned image, uint32_t value)
{
   const VkClearColorValue color = {.uint32 = {value, 0, 0, 1}};
   const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                          1};
   PROC(CmdClearColorImage)(cb, images[image], VK_IMAGE_LAYOUT_GENERAL, &color,
                            1, &range);
}

static void
clear_rp(VkCommandBuffer cb, unsigned image, uint32_t value)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = views[image],
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.color.uint32 = {value, 0, 0, 1},
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &info);
   PROC(CmdEndRendering)(cb);
}

/* A command buffer that ends with the clear. */
static VkCommandBuffer
clear_cb(unsigned image, uint32_t value)
{
   VkCommandBuffer cb = begin();
   clear(cb, image, value);
   return end(cb);
}

static void
copy_to(VkCommandBuffer cb, unsigned image)
{
   const VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {16, 16, 1},
   };
   PROC(CmdCopyBufferToImage)(cb, buffer, images[image],
                              VK_IMAGE_LAYOUT_GENERAL, 1, &region);
}

static void
copy_from(VkCommandBuffer cb, unsigned image)
{
   const VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {16, 16, 1},
   };
   PROC(CmdCopyImageToBuffer)(cb, images[image], VK_IMAGE_LAYOUT_GENERAL,
                              buffer, 1, &region);
}

static void
dispatch(VkCommandBuffer cb)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   PROC(CmdPushConstants)(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(address), &address);
   PROC(CmdDispatch)(cb, 1, 1, 1);
}

/* A pass that loads and stores the images and pretends to draw something. */
static struct hk_cs *
pass_area(VkCommandBuffer cb, const unsigned *image, unsigned count,
          uint32_t width)
{
   VkRenderingAttachmentInfo att[NUM_IMAGES];
   for (unsigned i = 0; i < count; ++i) {
      att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = views[image[i]],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {width, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = count,
      .pColorAttachments = att,
   };
   PROC(CmdBeginRendering)(cb, &info);
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false);
   CHECK(cs);
   cs->stats.cmds++;
   cmd->state.gfx.render.color_written = BITFIELD_MASK(count);
   PROC(CmdEndRendering)(cb);
   return cs;
}

static struct hk_cs *
pass(VkCommandBuffer cb, unsigned image)
{
   return pass_area(cb, &image, 1, SIZE);
}

static void
submit(const VkCommandBuffer *cbs, unsigned count)
{
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = count,
      .pCommandBuffers = cbs,
   };
   if (agx_chip_is_agx3d(dev->dev.chip)) {
      /* The shim has no kernel to submit to. Decide as a submission does. */
      struct vk_command_buffer *cmds[8];
      CHECK(count <= ARRAY_SIZE(cmds));
      for (unsigned i = 0; i < count; ++i)
         cmds[i] = &hk_cmd_buffer_from_handle(cbs[i])->vk;
      hk_zclear_resolve(dev, cmds, count, true);
      hk_cclear_resolve(cmds, count, true);
      return;
   }
   CHECK(PROC(QueueSubmit)(queue, 1, &info, VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(PROC(QueueWaitIdle)(queue) == VK_SUCCESS);
}
#define SUBMIT(...)                                                            \
   submit((VkCommandBuffer[]){__VA_ARGS__},                                    \
          ARRAY_SIZE(((VkCommandBuffer[]){__VA_ARGS__})))

static unsigned
launches(VkCommandBuffer cb)
{
   unsigned n = 0;
   list_for_each_entry(struct hk_cs, cs,
                       &hk_cmd_buffer_from_handle(cb)->control_streams, node) {
      if (cs->type == HK_CS_CDM)
         n += cs->stats.cmds;
   }
   return n;
}

static unsigned
renders(VkCommandBuffer cb)
{
   unsigned n = 0;
   list_for_each_entry(struct hk_cs, cs,
                       &hk_cmd_buffer_from_handle(cb)->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         n++;
   }
   return n;
}

static void
report(bool ok, const char *what)
{
   printf("%s %s, %s: %s\n", ok ? "ok  " : "FAIL", agx_chip_name(dev->dev.chip),
          context, what);
   failures += !ok;
}

#define OP(bg, rt) HK_FA_OP_HW((bg)->anatomy_ops[rt])

/* Which attachments the last submission started from a value, and which value:
 * `rts` of them, or none on chips that never defer a clear. */
static void
expect(const struct hk_cs *cs, unsigned rts, uint32_t value)
{
   const bool agx3 = agx_chip_agx3_path(dev->dev.chip);
   const struct hk_bg_eot *bg = hk_cclear_background(cs);
   if (!agx3)
      rts = 0;

   unsigned got = 0;
   for (unsigned i = 0; i < NUM_IMAGES; ++i) {
      if (OP(&cs->cr.bg.main, i) == AGX_BG_LOAD && OP(bg, i) == AGX_BG_CLEAR)
         got |= BITFIELD_BIT(i);
   }
   bool ok = got == rts && (rts != 0) == (bg != &cs->cr.bg.main);
   if (rts && ok) {
      ok = bg->usc && bg->usc != cs->cr.bg.main.usc &&
           cs->cclear->chosen_rts == rts;
      for (unsigned i = 0; i < cs->cclear->count; ++i) {
         if (rts & BITFIELD_BIT(cs->cclear->rt[i]))
            ok &= cs->cclear->layers[i].value.uint32[0] == value;
      }
   }
   printf("     starts %x, expected %x%s%s\n", got, rts,
          cs->cclear && cs->cclear->miss ? ", " : "",
          cs->cclear && cs->cclear->miss ? cs->cclear->miss : "");
   report(ok, rts ? "starts from the value" : "loads");
}

static void
release(const VkCommandBuffer *cbs, unsigned count)
{
   PROC(FreeCommandBuffers)(device, pool, count, cbs);
}
#define RELEASE(...)                                                           \
   release((VkCommandBuffer[]){__VA_ARGS__},                                   \
           ARRAY_SIZE(((VkCommandBuffer[]){__VA_ARGS__})))

static void
check_end_of_command_buffer(unsigned image)
{
   context = image_name[image];
   VkCommandBuffer a = begin();
   clear(a, image, 7);
   barrier(a, XFER, COLOR);
   end(a);
   VkCommandBuffer b = begin();
   struct hk_cs *cs = pass(b, image);
   end(b);
   const bool render_clear =
      image == COMPRESSED && agx_chip_raw_metadata_writes_stale(dev->dev.chip);
   report(render_clear ? renders(a) > 0 : launches(a) > 0,
          render_clear ? "the clear is a render" : "the clear is a fill");

   const unsigned rts = 1;
   SUBMIT(a, b);
   expect(cs, rts, 7);

   /* Without the fill in the submission, and with it again. */
   SUBMIT(b);
   expect(cs, 0, 0);
   SUBMIT(a, b);
   expect(cs, rts, 7);
   SUBMIT(a);
   SUBMIT(b);
   expect(cs, 0, 0);
   RELEASE(a, b);
}

static void
check_same_command_buffer(void)
{
   context = "same command buffer";
   VkCommandBuffer a = begin();
   clear(a, STORAGE, 7);
   barrier(a, XFER, COLOR);
   struct hk_cs *cs = pass(a, STORAGE);
   end(a);
   SUBMIT(a);
   if (agx_chip_agx3_path(dev->dev.chip)) {
      report(!launches(a) && OP(&cs->cr.bg.main, 0) == AGX_BG_CLEAR,
             "the pass takes the clear");
   }
   report(!cs->cclear, "and nothing is left to decide");
   RELEASE(a);
}

/* A pass that covers only a part keeps the other pixels, which the fill
 * wrote. */
static void
check_partial_area(void)
{
   context = "partial render area";
   VkCommandBuffer a = clear_cb(STORAGE, 7), b = begin();
   struct hk_cs *cs = pass_area(b, (unsigned[]){STORAGE}, 1, SIZE / 2);
   end(b);
   SUBMIT(a, b);
   expect(cs, 0, 0);
   report(launches(a) > 0, "the clear is a fill");
   RELEASE(a, b);
}

enum between {
   NOTHING,
   COPY_TO_IMAGE,
   COPY_TO_OTHER,
   COPY_FROM_IMAGE,
   DISPATCH,
   CLEAR_AGAIN,
   RENDER,
   EVENT,
   NUM_BETWEEN,
};
static const char *const between_name[NUM_BETWEEN] = {
   "empty command buffer",
   "copy to the image",
   "copy to another image",
   "copy from the image",
   "dispatch",
   "another clear",
   "render",
   "event",
};

/* Work between the clear and the pass: in a command buffer of its own, at the
 * start of the one with the pass, or at the end of the one with the clear. */
static void
check_between(enum between what, unsigned where, unsigned image)
{
   static const char *const where_name[] = {"between", "ahead of the pass",
                                            "after the clear"};
   char name[128];
   snprintf(name, sizeof(name), "%s %s, %s", between_name[what],
            where_name[where], image_name[image]);
   context = name;

   VkCommandBuffer a = begin();
   clear(a, image, 7);
   if (where != 2)
      end(a);
   VkCommandBuffer cb = where == 2 ? a : begin();
   struct hk_cs *first = NULL;
   barrier(cb, XFER, XFER | COMPUTE | COLOR);
   switch (what) {
   case COPY_TO_IMAGE:
      copy_to(cb, image);
      break;
   case COPY_TO_OTHER:
      copy_to(cb, OTHER);
      break;
   case COPY_FROM_IMAGE:
      copy_from(cb, image);
      break;
   case DISPATCH:
      dispatch(cb);
      break;
   case CLEAR_AGAIN:
      clear(cb, image, 9);
      break;
   case RENDER:
      first = pass(cb, image);
      break;
   case EVENT:
      PROC(CmdSetEvent)(cb, event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
      break;
   default:
      break;
   }
   barrier(cb, XFER | COMPUTE | COLOR, COLOR);
   if (where != 1)
      end(cb);
   VkCommandBuffer b = where == 1 ? cb : begin();
   struct hk_cs *cs = pass(b, image);
   end(b);
   if (where == 0)
      SUBMIT(a, cb, b);
   else
      SUBMIT(a, b);

   /* Disjoint transfers and copies from the image leave its clear value
    * intact, including after the clear in the same command buffer. */
   bool starts = false;
   uint32_t value = 7;
   switch (what) {
   case NOTHING:
   case COPY_TO_OTHER:
   case COPY_FROM_IMAGE:
      starts = true;
      break;
   case DISPATCH:
      starts = image == ATTACHMENT || image == COMPRESSED;
      break;
   case RENDER:
      /* Both passes may be one render. It starts where the first one does. */
      starts = cs == first && where == 1;
      break;
   case CLEAR_AGAIN:
      /* The pass takes a clear of its own command buffer. */
      starts = where != 1;
      value = 9;
      break;
   default:
      break;
   }
   if (what == CLEAR_AGAIN && where == 1 && agx_chip_agx3_path(dev->dev.chip)) {
      report(OP(&cs->cr.bg.main, 0) == AGX_BG_CLEAR && !cs->cclear,
             "the pass takes the later clear");
   } else {
      expect(cs, starts, value);
   }

   if (where == 0)
      RELEASE(a, cb, b);
   else
      RELEASE(a, b);
}

/* The pass was recorded when the image had another value. */
static void
check_other_value(void)
{
   context = "value changed after recording";
   VkCommandBuffer a = clear_cb(STORAGE, 7), b = begin();
   struct hk_cs *cs = pass(b, STORAGE);
   end(b);
   VkCommandBuffer c = clear_cb(STORAGE, 8);
   SUBMIT(c, b);
   expect(cs, 0, 0);
   SUBMIT(a, b);
   expect(cs, 1, 7);
   SUBMIT(a, c, b);
   expect(cs, 0, 0);
   RELEASE(a, b, c);
}

/* The submission has any combination of the fills. Attachments that all are
 * filled start from their value, otherwise one of them does. */
static void
check_attachments(void)
{
   const unsigned list[] = {COMPRESSED, OTHER, STORAGE};
   VkCommandBuffer comp_fill = clear_cb(COMPRESSED, 3);
   VkCommandBuffer fills[3] = {clear_cb(OTHER, 3), clear_cb(STORAGE, 3),
                               clear_cb(ATTACHMENT, 3)};
   VkCommandBuffer b = begin(), c = begin();
   struct hk_cs *two = pass_area(b, list, ARRAY_SIZE(list), SIZE);
   struct hk_cs *three =
      pass_area(c, (unsigned[]){OTHER, STORAGE, ATTACHMENT}, 3, SIZE);
   end(b);
   end(c);

   context = "all three attachments including compressed";
   SUBMIT(comp_fill, fills[0], fills[1], b);
   expect(two, 7, 3);
   context = "two of three attachments with compressed omitted";
   SUBMIT(fills[0], fills[1], b);
   expect(two, 2, 3);
   context = "first attachment";
   SUBMIT(fills[0], b);
   expect(two, 2, 3);
   context = "second attachment";
   SUBMIT(fills[1], b);
   expect(two, 4, 3);
   context = "no attachment";
   SUBMIT(b);
   expect(two, 0, 0);
   context = "all of three attachments";
   SUBMIT(fills[0], fills[1], fills[2], c);
   expect(three, 7, 3);
   context = "two of three attachments";
   SUBMIT(fills[1], fills[2], c);
   expect(three, 2, 3);
   RELEASE(comp_fill, fills[0], fills[1], fills[2], b, c);
}

static void
create_fmt_image(VkFormat format, VkImageAspectFlags aspects,
                 VkImageUsageFlags usage, VkImage *out_img,
                 VkDeviceMemory *out_mem, VkImageView *out_view)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, out_img) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, *out_img, &req);
   *out_mem = allocate(&req);
   CHECK(PROC(BindImageMemory)(device, *out_img, *out_mem, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo vinfo = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = *out_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspects, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &vinfo, NULL, out_view) == VK_SUCCESS);
}

/* Compressed G-buffer MRT formats (R11G11B10_FLOAT, RGBA8_UNORM, RGB10A2_UNORM)
 * + split D32_SFLOAT_S8_UINT cleared via both vkCmdClear*Image and an empty
 * clear-only render pass, then loaded in a subsequent CB's G-buffer pass. */
static void
check_gbuffer_formats_and_empty_clear_pass(void)
{
   const bool agx3 = agx_chip_agx3_path(dev->dev.chip);
   const VkFormat cfmts[3] = {
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
   };
   VkImage cimg[3], dsimg;
   VkDeviceMemory cmem[3], dsmem;
   VkImageView cview[3], dsview;
   for (unsigned i = 0; i < 3; ++i) {
      create_fmt_image(cfmts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &cimg[i], &cmem[i],
                       &cview[i]);
   }
   create_fmt_image(VK_FORMAT_D32_SFLOAT_S8_UINT,
                    VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &dsimg, &dsmem,
                    &dsview);

   const VkClearColorValue clear_f11 = {.float32 = {0.0f, 0.5f, 1.0f, 1.0f}};
   const VkClearColorValue clear_norm = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}};
   const VkClearColorValue clear_half = {.float32 = {0.5f, 0.0f, 0.0f, 1.0f}};
   const VkClearDepthStencilValue clear_ds = {.depth = 0.5f, .stencil = 0x2a};
   const VkImageSubresourceRange crange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                           1};
   const VkImageSubresourceRange dsrange = {
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};

   /* 1. vkCmdClearColorImage + vkCmdClearDepthStencilImage in CB0 -> G-buffer
    * LOAD pass in CB1. */
   context = "compressed G-buffer formats + D32S8 via CmdClear*Image";
   VkCommandBuffer a = begin();
   PROC(CmdClearColorImage)(a, cimg[0], VK_IMAGE_LAYOUT_GENERAL, &clear_f11, 1,
                            &crange);
   PROC(CmdClearColorImage)(a, cimg[1], VK_IMAGE_LAYOUT_GENERAL, &clear_norm, 1,
                            &crange);
   PROC(CmdClearColorImage)(a, cimg[2], VK_IMAGE_LAYOUT_GENERAL, &clear_norm, 1,
                            &crange);
   PROC(CmdClearDepthStencilImage)(a, dsimg, VK_IMAGE_LAYOUT_GENERAL, &clear_ds,
                                   1, &dsrange);
   barrier(a, XFER, COLOR);
   end(a);

   VkRenderingAttachmentInfo catts[3];
   for (unsigned i = 0; i < 3; ++i) {
      catts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = cview[i],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   const VkRenderingAttachmentInfo dsatt = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = dsview,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo gbuf_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 3,
      .pColorAttachments = catts,
      .pDepthAttachment = &dsatt,
      .pStencilAttachment = &dsatt,
   };

   VkCommandBuffer b = begin();
   PROC(CmdBeginRendering)(b, &gbuf_info);
   struct hk_cmd_buffer *bcmd = hk_cmd_buffer_from_handle(b);
   struct hk_cs *cs = hk_cmd_buffer_get_cs(bcmd, false);
   CHECK(cs);
   cs->stats.cmds++;
   bcmd->state.gfx.render.color_written = 0x7;
   bcmd->state.gfx.render.g17p_zls_elide_mask = 0;
   bcmd->state.gfx.render.g17p_zls_written =
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   PROC(CmdEndRendering)(b);
   end(b);

   SUBMIT(a, b);
   const struct hk_bg_eot *bg = hk_cclear_background(cs);
   if (agx3) {
      report(bg != &cs->cr.bg.main && cs->cclear &&
                cs->cclear->chosen_rts == 0x7,
             "all 3 compressed G-buffer color targets start from value");
      report(hk_zclear_stream_starts_depth(cs) &&
                cs->zclear.depth.value == fui(0.5f),
             "compressed D32_SFLOAT depth starts from value");
      report(hk_zclear_stream_starts_stencil(cs) &&
                cs->zclear.stencil.value == 0x2a,
             "compressed S8_UINT stencil starts from value");
   } else {
      report(bg == &cs->cr.bg.main && !hk_zclear_stream_starts_depth(cs) &&
                !hk_zclear_stream_starts_stencil(cs),
             "AGX2 loads");
   }

   /* Submitting CB1 alone falls back to load for color, depth, and stencil. */
   SUBMIT(b);
   report(hk_cclear_background(cs) == &cs->cr.bg.main &&
             !hk_zclear_stream_starts_depth(cs) &&
             !hk_zclear_stream_starts_stencil(cs),
          "without clear CB, color/depth/stencil load");

   /* Negative check: non-0/1 normalized clear value (0.5) on RGBA8_UNORM must
    * not start from value. */
   context = "RGBA8_UNORM non-endpoint clear value rejected";
   VkCommandBuffer bad = begin();
   PROC(CmdClearColorImage)(bad, cimg[1], VK_IMAGE_LAYOUT_GENERAL, &clear_half,
                            1, &crange);
   end(bad);
   VkCommandBuffer bad_use = begin();
   const VkRenderingInfo one_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &catts[1],
   };
   PROC(CmdBeginRendering)(bad_use, &one_info);
   struct hk_cmd_buffer *bucmd = hk_cmd_buffer_from_handle(bad_use);
   struct hk_cs *bucs = hk_cmd_buffer_get_cs(bucmd, false);
   CHECK(bucs);
   bucs->stats.cmds++;
   bucmd->state.gfx.render.color_written = 1;
   PROC(CmdEndRendering)(bad_use);
   end(bad_use);
   SUBMIT(bad, bad_use);
   report(hk_cclear_background(bucs) == &bucs->cr.bg.main,
          "0.5 on RGBA8_UNORM falls back to load");
   RELEASE(a, b, bad, bad_use);

   /* 2. Empty clear-only render pass in CB0 -> G-buffer LOAD pass in CB1. */
   context = "empty clear-only render pass feeds G-buffer color + D32S8";
   VkRenderingAttachmentInfo clear_catts[2];
   for (unsigned i = 0; i < 2; ++i) {
      clear_catts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = cview[i],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue.color = i == 0 ? clear_f11 : clear_norm,
      };
   }
   const VkRenderingAttachmentInfo clear_dsatt = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = dsview,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.depthStencil = {.depth = 1.0f, .stencil = 0x55},
   };
   const VkRenderingInfo empty_clear_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 2,
      .pColorAttachments = clear_catts,
      .pDepthAttachment = &clear_dsatt,
      .pStencilAttachment = &clear_dsatt,
   };
   VkCommandBuffer ec0 = begin();
   PROC(CmdBeginRendering)(ec0, &empty_clear_info);
   PROC(CmdEndRendering)(ec0);
   barrier(ec0, COLOR, COLOR);
   end(ec0);

   const VkRenderingInfo load2_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 2,
      .pColorAttachments = catts,
      .pDepthAttachment = &dsatt,
      .pStencilAttachment = &dsatt,
   };
   VkCommandBuffer ec1 = begin();
   PROC(CmdBeginRendering)(ec1, &load2_info);
   struct hk_cmd_buffer *ec1_cmd = hk_cmd_buffer_from_handle(ec1);
   struct hk_cs *ec1_cs = hk_cmd_buffer_get_cs(ec1_cmd, false);
   CHECK(ec1_cs);
   ec1_cs->stats.cmds++;
   ec1_cmd->state.gfx.render.color_written = 0x3;
   ec1_cmd->state.gfx.render.g17p_zls_elide_mask = 0;
   ec1_cmd->state.gfx.render.g17p_zls_written =
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   PROC(CmdEndRendering)(ec1);
   end(ec1);

   SUBMIT(ec0, ec1);
   if (agx3) {
      report(hk_cclear_background(ec1_cs) != &ec1_cs->cr.bg.main &&
                ec1_cs->cclear && ec1_cs->cclear->chosen_rts == 0x3,
             "empty clear render pass feeds both color targets");
      report(hk_zclear_stream_starts_depth(ec1_cs) &&
                ec1_cs->zclear.depth.value == fui(1.0f),
             "empty clear render pass feeds depth");
      report(hk_zclear_stream_starts_stencil(ec1_cs) &&
                ec1_cs->zclear.stencil.value == 0x55,
             "empty clear render pass feeds stencil");
   } else {
      report(hk_cclear_background(ec1_cs) == &ec1_cs->cr.bg.main &&
                !hk_zclear_stream_starts_depth(ec1_cs) &&
                !hk_zclear_stream_starts_stencil(ec1_cs),
             "AGX2 loads");
   }
   RELEASE(ec0, ec1);

   for (unsigned i = 0; i < 3; ++i) {
      PROC(DestroyImageView)(device, cview[i], NULL);
      PROC(DestroyImage)(device, cimg[i], NULL);
      PROC(FreeMemory)(device, cmem[i], NULL);
   }
   PROC(DestroyImageView)(device, dsview, NULL);
   PROC(DestroyImage)(device, dsimg, NULL);
   PROC(FreeMemory)(device, dsmem, NULL);
}

/* Non-aliased storage image cleared while layout-hidden (TRANSFER_DST_OPTIMAL
 * or COLOR_ATTACHMENT_OPTIMAL) survives an unrelated compute dispatch in the
 * same command buffer, while a barrier exposing GENERAL makes it load. */
static void
check_layout_hidden_storage(void)
{
   const VkClearColorValue color = {.uint32 = {7, 0, 0, 1}};
   const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                          1};

   context = "layout-hidden STORAGE clear survives unrelated dispatch";
   VkCommandBuffer a = begin();
   PROC(CmdClearColorImage)(a, images[STORAGE],
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1,
                            &range);
   {
      const VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = XFER,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = COLOR,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = images[STORAGE],
         .subresourceRange = range,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      PROC(CmdPipelineBarrier2)(a, &dep);
   }
   dispatch(a);
   barrier(a, COMPUTE, COLOR);
   struct hk_cs *cs_ok = pass(a, STORAGE);
   end(a);
   SUBMIT(a);
   expect(cs_ok, 1, 7);

   context = "layout-hidden STORAGE exposed to GENERAL loads after dispatch";
   VkCommandBuffer b = begin();
   PROC(CmdClearColorImage)(b, images[STORAGE],
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1,
                            &range);
   {
      const VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = XFER,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = COMPUTE | COLOR,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = images[STORAGE],
         .subresourceRange = range,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      PROC(CmdPipelineBarrier2)(b, &dep);
   }
   dispatch(b);
   barrier(b, COMPUTE, COLOR);
   struct hk_cs *cs_exp = pass(b, STORAGE);
   end(b);
   SUBMIT(b);
   expect(cs_exp, 0, 0);

   RELEASE(a, b);
}

/* Kept clear-only render passes at the end of a command buffer (under
 * ORDERED_PARTIAL_RENDERS / load_hazard_frag) still feed cross-CB hk_cclear
 * load-op elision when untainted, including after coalescing compressed and
 * uncompressed clears into one VDM, when followed by a disjoint draw pass, or
 * across intra-CB / cross-CB compute dispatches while a non-aliased storage
 * target stays layout-hidden, while cross-CB layout exposure or later VA
 * aliasing falls back to load. */
static void
check_kept_vdm_end_of_cb(void)
{
   const bool saved_load_hazard_frag = dev->load_hazard_frag;
   dev->load_hazard_frag = true;

   const unsigned imgs[] = {STORAGE, ATTACHMENT};
   for (unsigned i = 0; i < ARRAY_SIZE(imgs); ++i) {
      const unsigned image = imgs[i];
      char name[128];
      snprintf(name, sizeof(name), "kept clear VDM at end of CB, %s",
               image_name[image]);
      context = name;

      VkCommandBuffer a = begin();
      clear_rp(a, image, 11);
      end(a);
      VkCommandBuffer b = begin();
      struct hk_cs *cs = pass(b, image);
      end(b);

      if (agx_chip_agx3_path(dev->dev.chip)) {
         report(renders(a) == 1 && launches(a) == 0,
                "the clear stays a single VDM render");
      }
      SUBMIT(a, b);
      expect(cs, 1, 11);
      SUBMIT(b);
      expect(cs, 0, 0);
      SUBMIT(a, b);
      expect(cs, 1, 11);
      SUBMIT(a);
      SUBMIT(b);
      expect(cs, 0, 0);
      RELEASE(a, b);
   }

   context = "coalesced compressed + uncompressed clear VDM at end of CB";
   {
      VkCommandBuffer a = begin();
      clear_rp(a, COMPRESSED, 0);
      clear_rp(a, STORAGE, 13);
      end(a);
      VkCommandBuffer b = begin();
      struct hk_cs *cs = pass(b, STORAGE);
      end(b);

      if (agx_chip_agx3_path(dev->dev.chip)) {
         report(renders(a) == 1 && launches(a) == 0,
                "compressed and uncompressed clears coalesce into one VDM");
      }
      SUBMIT(a, b);
      expect(cs, 1, 13);
      SUBMIT(b);
      expect(cs, 0, 0);
      RELEASE(a, b);
   }

   context = "non-tail kept clear VDM followed by disjoint draw pass";
   {
      VkCommandBuffer a = begin();
      clear_rp(a, STORAGE, 13);
      pass(a, OTHER);
      end(a);
      VkCommandBuffer b = begin();
      struct hk_cs *cs = pass(b, STORAGE);
      end(b);

      if (agx_chip_agx3_path(dev->dev.chip)) {
         report(renders(a) == 2 && launches(a) == 0,
                "clear VDM stays ahead of disjoint draw pass");
      }
      SUBMIT(a, b);
      expect(cs, 1, 13);
      RELEASE(a, b);
   }

   context = "non-tail kept clear VDM followed by shader dispatch, STORAGE";
   {
      VkCommandBuffer a = begin();
      clear_rp(a, STORAGE, 13);
      dispatch(a);
      end(a);
      VkCommandBuffer b = begin();
      struct hk_cs *cs = pass(b, STORAGE);
      end(b);
      VkCommandBuffer c = begin();
      dispatch(c);
      barrier(c, COMPUTE, COLOR);
      struct hk_cs *cs_hidden = pass(c, STORAGE);
      end(c);
      VkCommandBuffer d = begin();
      {
         const VkImageMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = COLOR,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = COMPUTE | COLOR,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                             VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = images[STORAGE],
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bar,
         };
         PROC(CmdPipelineBarrier2)(d, &dep);
      }
      dispatch(d);
      barrier(d, COMPUTE, COLOR);
      struct hk_cs *cs_exp = pass(d, STORAGE);
      end(d);

      if (agx_chip_agx3_path(dev->dev.chip)) {
         report(renders(a) == 1,
                "clear VDM stays across dispatch on non-aliased target");
      }
      /* Non-aliased STORAGE cleared in COLOR_ATTACHMENT_OPTIMAL stays
       * layout-hidden across unrelated compute dispatches in the same CB and
       * across CBs when no layout-exposing barrier intervenes. */
      SUBMIT(a, b);
      expect(cs, 1, 13);
      SUBMIT(a, c);
      expect(cs_hidden, 1, 13);
      /* An exposing barrier to GENERAL before CB d's shader falls back to load. */
      SUBMIT(a, d);
      expect(cs_exp, 0, 0);
      /* A subsequent VA alias bind invalidates hidden_shader at submit. */
      p_atomic_inc(&dev->image_va_alias_gen);
      SUBMIT(a, b);
      expect(cs, 0, 0);
      SUBMIT(a, c);
      expect(cs_hidden, 0, 0);
      RELEASE(a, b, c, d);
   }

   context = "non-tail kept clear VDM followed by shader dispatch, ATTACHMENT";
   {
      VkCommandBuffer a = begin();
      clear_rp(a, ATTACHMENT, 15);
      dispatch(a);
      end(a);
      VkCommandBuffer b = begin();
      struct hk_cs *cs = pass(b, ATTACHMENT);
      end(b);

      if (agx_chip_agx3_path(dev->dev.chip)) {
         report(renders(a) == 1,
                "clear VDM stays across dispatch on attachment-only target");
      }
      SUBMIT(a, b);
      expect(cs, 1, 15);
      RELEASE(a, b);
   }

   dev->load_hazard_frag = saved_load_hazard_frag;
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
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceFeatures available;
   IPROC(GetPhysicalDeviceFeatures)(pdev, &available);
   const VkPhysicalDeviceFeatures features = {
      .sparseBinding = available.sparseBinding,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .pEnabledFeatures = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   PROC(GetDeviceQueue)(device, 0, 0, &queue);
   /* What each background program does is only noted for the profiler. */
   CHECK(dev->frame_anatomy);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);
   const VkEventCreateInfo event_info = {
      .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
   };
   CHECK(PROC(CreateEvent)(device, &event_info, NULL, &event) == VK_SUCCESS);

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4096,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   memory[NUM_IMAGES] = allocate(&req);
   CHECK(PROC(BindBufferMemory)(device, buffer, memory[NUM_IMAGES], 0) ==
         VK_SUCCESS);
   address = PROC(GetBufferDeviceAddress)(
      device, &(VkBufferDeviceAddressInfo){
                 .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                 .buffer = buffer,
              });

   const VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                     sizeof(address)};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(compute_code),
      .pCode = compute_code,
   };
   const VkComputePipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &module_info,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .pName = "main",
         },
      .layout = layout,
   };
   CHECK(PROC(CreateComputePipelines)(device, VK_NULL_HANDLE, 1, &pipeline_info,
                                      NULL, &pipeline) == VK_SUCCESS);

   create_image(STORAGE, VK_IMAGE_USAGE_STORAGE_BIT);
   create_image(ATTACHMENT, 0);
   create_image(OTHER, VK_IMAGE_USAGE_STORAGE_BIT);
   create_image(COMPRESSED, 0);

   check_end_of_command_buffer(STORAGE);
   check_end_of_command_buffer(ATTACHMENT);
   check_end_of_command_buffer(COMPRESSED);
   check_same_command_buffer();
   check_partial_area();
   for (unsigned what = 0; what < NUM_BETWEEN; ++what) {
      for (unsigned where = 0; where < 3; ++where) {
         check_between(what, where, STORAGE);
         check_between(what, where, ATTACHMENT);
         check_between(what, where, COMPRESSED);
      }
   }
   check_other_value();
   check_attachments();

   /* Creating an unrelated sparse buffer used to disable every subsequent
    * colour and depth/stencil clear on this device, even after destruction.
    */
   if (features.sparseBinding) {
      context = "unrelated sparse buffer";
      const VkBufferCreateInfo sparse_info = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
         .size = 65536,
         .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      };
      VkBuffer sparse;
      CHECK(PROC(CreateBuffer)(device, &sparse_info, NULL, &sparse) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&dev->sparse_used));
      check_end_of_command_buffer(ATTACHMENT);
      PROC(DestroyBuffer)(device, sparse, NULL);
   }
   check_gbuffer_formats_and_empty_clear_pass();
   check_layout_hidden_storage();
   check_kept_vdm_end_of_cb();

   context = "teardown";
   PROC(DestroyPipeline)(device, pipeline, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   for (unsigned i = 0; i < NUM_IMAGES; ++i)
      destroy_image(i);
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, memory[NUM_IMAGES], NULL);
   PROC(DestroyEvent)(device, event, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
