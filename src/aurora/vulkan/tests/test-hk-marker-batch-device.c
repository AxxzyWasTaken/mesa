/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Buffer markers between render passes (run under the no-op DRM shim, one run
 * per chip).
 *
 * vkCmdWriteBufferMarker2AMD outside a render pass is compute work. If only
 * transfers and the host can access the buffer, the driver keeps markers
 * pending (struct hk_marker_pending), so that they don't keep a pass from
 * continuing the render of the one before it, or from taking an image clear as
 * its load operation. Each case is recorded without markers, with markers that
 * can stay pending, and with markers in a buffer that a shader could read,
 * which are written at once.
 *
 * The other cases check what must not change: the order of the writes, what
 * they wait for and what waits for them, and which commands write them.
 */
#include "aurora/libagx/query.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"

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

#define COLOR    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
#define GRAPHICS VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT
#define XFER     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
#define ALL      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
#define TOP      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
#define HOST     VK_PIPELINE_STAGE_2_HOST_BIT

#define COLOR_RW                                                               \
   (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |                                    \
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT)
#define ANY (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)

#define NUM_MARKERS  (HK_MARKER_PENDING_MAX + 8)
#define MARKER_BYTES (NUM_MARKERS * 4)

/* KEPT: transfers only. STORAGE: shaders can access it as well. SHARED: like
 * KEPT, but the first half of its memory is that of a storage buffer. COPY is
 * for copies. */
enum { KEPT, STORAGE, SHARED, SHARED_STORAGE, COPY, NUM_BUFFERS };
static VkBuffer buffers[NUM_BUFFERS];
static VkDeviceMemory buffer_memory[NUM_BUFFERS];

enum { FIRST, SECOND, NUM_TARGETS };
static VkImage images[NUM_TARGETS];
static VkDeviceMemory image_memory[NUM_TARGETS];
static VkImageView views[NUM_TARGETS];

static VkCommandPool pool;
static VkEvent event;

static void
report(bool ok, const char *what)
{
   printf("%s %s, %s: %s\n", ok ? "ok  " : "FAIL", agx_chip_name(dev->dev.chip),
          context, what);
   failures += !ok;
}

static void
create_buffer(unsigned i, VkDeviceSize size, VkBufferUsageFlags usage,
              VkDeviceMemory memory)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
   };
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buffers[i]) == VK_SUCCESS);
   if (!memory) {
      VkMemoryRequirements req;
      PROC(GetBufferMemoryRequirements)(device, buffers[i], &req);
      const VkMemoryAllocateInfo alloc = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
      };
      CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &buffer_memory[i]) ==
            VK_SUCCESS);
      memory = buffer_memory[i];
   }
   CHECK(PROC(BindBufferMemory)(device, buffers[i], memory, 0) == VK_SUCCESS);
}

static void
create_target(unsigned i)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &images[i]) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, images[i], &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &image_memory[i]) ==
         VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, images[i], image_memory[i], 0) ==
         VK_SUCCESS);
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = images[i],
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &views[i]) == VK_SUCCESS);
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

static void
finish(VkCommandBuffer cb)
{
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   CHECK(!hk_cmd_buffer_from_handle(cb)->marker_pending.count);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

static void
begin_pass(VkCommandBuffer cb, unsigned target, VkRenderingFlags flags)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = views[target],
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = flags,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &info);
}

/* Pretend that the pass drew something. */
static struct hk_cs *
draw(VkCommandBuffer cb)
{
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false);
   CHECK(cs);
   cs->stats.cmds++;
   cmd->state.gfx.render.color_written = 1;
   return cs;
}

static struct hk_cs *
pass(VkCommandBuffer cb, unsigned target)
{
   begin_pass(cb, target, 0);
   struct hk_cs *cs = draw(cb);
   PROC(CmdEndRendering)(cb);
   return cs;
}

static void
marker(VkCommandBuffer cb, int buffer, VkPipelineStageFlags2 stage,
       unsigned index, uint32_t value)
{
   if (buffer >= 0) {
      PROC(CmdWriteBufferMarker2AMD)(cb, stage, buffers[buffer], index * 4,
                                     value);
   }
}

static void
barrier(VkCommandBuffer cb, VkPipelineStageFlags2 src,
        VkAccessFlags2 src_access, VkPipelineStageFlags2 dst,
        VkAccessFlags2 dst_access)
{
   const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = src_access,
      .dstStageMask = dst,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memory,
   };
   PROC(CmdPipelineBarrier2)(cb, &info);
}

static void
copy(VkCommandBuffer cb)
{
   const VkBufferCopy region = {0, MARKER_BYTES, MARKER_BYTES};
   PROC(CmdCopyBuffer)(cb, buffers[COPY], buffers[COPY], 1, &region);
}

static unsigned
pending(VkCommandBuffer cb)
{
   return hk_cmd_buffer_from_handle(cb)->marker_pending.count;
}

static unsigned
queued(const struct hk_cs *cs)
{
   return cs ? util_dynarray_num_elements(&cs->imm_writes,
                                          struct libagx_imm_write)
             : 0;
}

/* Whether the queued writes of a stream are the given markers. */
static bool
queued_are(const struct hk_cs *cs, unsigned buffer, const unsigned *index,
           const uint32_t *value, unsigned count)
{
   if (queued(cs) != count || !cs->imm_writes_ordered)
      return false;
   VK_FROM_HANDLE(hk_buffer, buf, buffers[buffer]);
   for (unsigned i = 0; i < count; ++i) {
      const struct libagx_imm_write *w =
         util_dynarray_element(&cs->imm_writes, struct libagx_imm_write, i);
      if (w->address != hk_buffer_address_rw(buf, index[i] * 4) ||
          w->value != value[i])
         return false;
   }
   return true;
}

/* The streams of a command buffer. A compute stream counts if it launches
 * anything or is going to. */
struct shape {
   unsigned renders, streams, launches;
   struct hk_cs *first_render, *last_render, *last_compute;
};

static struct shape
shape(VkCommandBuffer cb)
{
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   struct shape s = {0};
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM) {
         s.renders++;
         s.first_render = s.first_render ?: cs;
         s.last_render = cs;
      } else if (cs->stats.cmds || cs->imm_writes.size) {
         s.streams++;
         s.launches += cs->stats.cmds + (cs->imm_writes.size != 0);
         s.last_compute = cs;
      }
   }
   return s;
}

static bool
waits_for(const struct hk_cs *cs, const struct hk_cs *other)
{
   if (!cs || !other)
      return false;
   const struct hk_cs *cut =
      cs->sync.dep[other->type == HK_CS_CDM ? HK_SYNC_CDM : HK_SYNC_VDM].cut;
   return cut && cut->sync.seq >= other->sync.seq;
}

static void
print_shape(const char *name, const struct shape *s)
{
   printf("     %-28s %u renders, %u compute streams, %u launches\n", name,
          s->renders, s->streams, s->launches);
}

/* Two passes that draw to the same image, with markers around the barrier
 * between them. The first marker comes before both: if its stream were still
 * open, the full barrier would write it there, and the second pass could not
 * continue the render. */
static void
check_same_target(bool narrow)
{
   context = narrow ? "same target" : "same target, full barrier";
   struct shape s[3];
   for (int buffer = -1; buffer <= STORAGE; ++buffer) {
      VkCommandBuffer cb = begin();
      struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
      marker(cb, buffer, TOP, 0, 1);
      pass(cb, FIRST);
      marker(cb, buffer, ALL, 1, 2);
      if (narrow)
         barrier(cb, COLOR, COLOR_RW, COLOR, COLOR_RW);
      else
         barrier(cb, ALL, ANY, ALL, ANY);
      marker(cb, buffer, TOP, 2, 3);
      struct hk_cs *last = pass(cb, FIRST);
      marker(cb, buffer, ALL, 3, 4);
      hk_marker_pending_flush(cmd);
      s[buffer + 1] = shape(cb);
      print_shape(buffer < 0       ? "no markers"
                  : buffer == KEPT ? "kept"
                                   : "at once",
                  &s[buffer + 1]);
      if (buffer >= 0) {
         report(waits_for(s[buffer + 1].last_compute, last),
                "the last marker waits for the last pass");
      }
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      finish(cb);
   }
   /* Without this the case shows nothing. */
   report(s[0].renders == 1, "without markers the passes share a render");
   report(s[1].renders == s[0].renders, "pending markers split no render");
   report(s[1].launches == 2, "one launch before the render and one after it");
   report(s[1].launches < s[2].launches && s[1].streams < s[2].streams,
          "fewer launches than when written at once");
   report(s[2].renders == 2, "markers that are written at once split it");
}

/* The second pass has another target: the markers are written before it, in one
 * launch, and it still waits for the first pass. */
static void
check_other_target(void)
{
   context = "other target";
   struct shape s[3];
   VkCommandBuffer reference = VK_NULL_HANDLE;
   for (int buffer = -1; buffer <= STORAGE; ++buffer) {
      VkCommandBuffer cb = begin();
      pass(cb, FIRST);
      marker(cb, buffer, ALL, 0, 1);
      barrier(cb, ALL, ANY, ALL, ANY);
      marker(cb, buffer, ALL, 1, 2);
      barrier(cb, ALL, ANY, ALL, ANY);
      marker(cb, buffer, TOP, 2, 3);
      pass(cb, SECOND);
      CHECK(!pending(cb));
      s[buffer + 1] = shape(cb);
      const struct shape *n = &s[buffer + 1];
      print_shape(buffer < 0       ? "no markers"
                  : buffer == KEPT ? "kept"
                                   : "at once",
                  n);
      report(n->renders == 2, "two renders");
      if (buffer == KEPT) {
         report(waits_for(n->last_render, n->first_render) ==
                   waits_for(s[0].last_render, s[0].first_render),
                "the second render waits for the first one as without markers");
         report(waits_for(n->last_compute, n->first_render),
                "the markers wait for the first render");
         report(!waits_for(n->last_render, n->last_compute),
                "the second render doesn't wait for the markers");
      }
      /* The streams of s[0] are still needed. */
      if (buffer < 0)
         reference = cb;
      else
         finish(cb);
   }
   report(s[1].launches == s[0].launches + 1, "one launch for all markers");
   report(s[1].launches <= s[2].launches, "no more than when written at once");
   finish(reference);
}

/* The only dependency between two passes leads through a marker: it waits for
 * the first one, and the second one waits for transfers. */
static void
check_chain(void)
{
   context = "dependency chain";
   for (unsigned with_marker = 0; with_marker < 2; ++with_marker) {
      VkCommandBuffer cb = begin();
      pass(cb, FIRST);
      marker(cb, with_marker ? KEPT : -1, COLOR, 0, 1);
      barrier(cb, XFER, VK_ACCESS_2_TRANSFER_WRITE_BIT, GRAPHICS, ANY);
      pass(cb, SECOND);
      const struct shape s = shape(cb);
      CHECK(s.renders == 2);
      const bool waits = waits_for(s.last_render, s.first_render);
      if (with_marker)
         report(waits, "the second pass waits for the first one");
      else
         printf("     without the marker it %s\n",
                waits ? "waits as well" : "doesn't wait");
      finish(cb);
   }
}

/* A pass takes the clear before it as its load operation, although a marker
 * waits for that clear. */
static void
check_clear(void)
{
   context = "clear";
   struct shape s[3];
   for (int buffer = -1; buffer <= STORAGE; ++buffer) {
      VkCommandBuffer cb = begin();
      const VkClearColorValue value = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}};
      const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                             1};
      PROC(CmdClearColorImage)(cb, images[FIRST], VK_IMAGE_LAYOUT_GENERAL,
                               &value, 1, &range);
      marker(cb, buffer, XFER, 0, 1);
      barrier(cb, XFER, VK_ACCESS_2_TRANSFER_WRITE_BIT, COLOR, COLOR_RW);
      struct hk_cs *render = pass(cb, FIRST);
      s[buffer + 1] = shape(cb);
      print_shape(buffer < 0       ? "no markers"
                  : buffer == KEPT ? "kept"
                                   : "at once",
                  &s[buffer + 1]);
      if (buffer == KEPT && pending(cb)) {
         hk_marker_pending_flush(hk_cmd_buffer_from_handle(cb));
         report(waits_for(shape(cb).last_compute, render),
                "the marker waits for the pass that clears");
      }
      finish(cb);
   }
   report(s[1].renders == s[0].renders,
          "as many renders as without the marker");
   /* If the clear is a fill anyway, the marker is one more launch. */
   if (!s[0].launches)
      report(!s[1].launches, "the clear is no fill");
}

/* A pass still loads nothing from an image that a layout transition discarded
 * after the marker. */
static void
check_discard(void)
{
   context = "discarded image";
   for (int buffer = -1; buffer <= KEPT; ++buffer) {
      VkCommandBuffer cb = begin();
      marker(cb, buffer, ALL, 0, 1);
      const VkImageMemoryBarrier2 image = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = COLOR,
         .srcAccessMask = COLOR_RW,
         .dstStageMask = COLOR,
         .dstAccessMask = COLOR_RW,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = images[FIRST],
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &image,
      };
      PROC(CmdPipelineBarrier2)(cb, &info);
      begin_pass(cb, FIRST, 0);
      report(
         hk_cmd_buffer_from_handle(cb)->state.gfx.render.color_att[0].undef_load,
         buffer < 0 ? "no load without a marker" : "nor with one before it");
      report(!pending(cb), "nothing pending");
      draw(cb);
      PROC(CmdEndRendering)(cb);
      finish(cb);
   }
}

/* Which markers stay pending. */
static void
check_eligible(void)
{
   context = "eligible";
   VkCommandBuffer cb = begin();
   marker(cb, STORAGE, ALL, 0, 1);
   report(!pending(cb), "a storage buffer is written at once");
   marker(cb, SHARED, ALL, 0, 1);
   report(!pending(cb), "so is one that shares its memory");
   marker(cb, SHARED, ALL, NUM_MARKERS - 1, 1);
   report(pending(cb) == 1, "but not where it doesn't");
   marker(cb, KEPT, ALL, 0, 1);
   report(pending(cb) == 2, "a buffer for transfers stays pending");
   marker(cb, STORAGE, ALL, 0, 2);
   report(!pending(cb), "a write at once writes the pending ones");
   finish(cb);
}

/* The markers are written in order and none is lost, even if there are more
 * than fit. */
static void
check_order(void)
{
   context = "order";
   unsigned index[NUM_MARKERS];
   uint32_t value[NUM_MARKERS];
   VkCommandBuffer cb = begin();
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   for (unsigned i = 0; i < NUM_MARKERS; ++i) {
      /* The same places again and again */
      index[i] = i % 3;
      value[i] = i + 1;
      marker(cb, KEPT, i & 1 ? ALL : TOP, index[i], value[i]);
      if (i + 1 == HK_MARKER_PENDING_MAX)
         report(pending(cb) == HK_MARKER_PENDING_MAX, "all pending");
   }
   report(pending(cb) == NUM_MARKERS - HK_MARKER_PENDING_MAX,
          "one too many writes the others");
   hk_marker_pending_flush(cmd);
   report(!pending(cb) &&
             queued_are(cmd->current_cs.cs, KEPT, index, value, NUM_MARKERS),
          "all written in order");
   finish(cb);
}

/* What writes them, and what doesn't. */
static void
check_commands(void)
{
   context = "commands";
   enum {
      XFER_BARRIER,
      FULL_BARRIER,
      HOST_BARRIER,
      EVENT,
      FILL,
      COPIES,
      SUSPENDING,
      NUM_COMMANDS
   };
   static const char *const names[] = {
      "a barrier between transfers doesn't write them",
      "a barrier without the host doesn't",
      "a barrier for the host does",
      "an event does",
      "a fill does",
      "a copy does",
      "a pass that is suspended does",
   };
   STATIC_ASSERT(ARRAY_SIZE(names) == NUM_COMMANDS);

   for (unsigned c = 0; c < NUM_COMMANDS; ++c) {
      VkCommandBuffer cb = begin();
      /* This one could continue a render. */
      if (c == SUSPENDING)
         pass(cb, FIRST);
      marker(cb, KEPT, ALL, 0, 1);
      CHECK(pending(cb) == 1);
      if (c == SUSPENDING)
         barrier(cb, COLOR, COLOR_RW, COLOR, COLOR_RW);
      const VkMemoryBarrier2 memory = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = ALL,
         .srcAccessMask = ANY,
         .dstStageMask = ALL,
         .dstAccessMask = ANY,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &memory,
      };
      switch (c) {
      case XFER_BARRIER:
         barrier(cb, XFER, VK_ACCESS_2_TRANSFER_WRITE_BIT, XFER,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT);
         break;
      case FULL_BARRIER:
         barrier(cb, ALL, VK_ACCESS_2_TRANSFER_WRITE_BIT, GRAPHICS, COLOR_RW);
         break;
      case HOST_BARRIER:
         barrier(cb, XFER, VK_ACCESS_2_TRANSFER_WRITE_BIT, HOST,
                 VK_ACCESS_2_HOST_READ_BIT);
         break;
      case EVENT:
         PROC(CmdSetEvent2)(cb, event, &dep);
         break;
      case FILL:
         PROC(CmdFillBuffer)(cb, buffers[COPY], 0, MARKER_BYTES, 0);
         break;
      case COPIES:
         copy(cb);
         break;
      case SUSPENDING:
         begin_pass(cb, FIRST, VK_RENDERING_SUSPENDING_BIT);
         break;
      }
      const bool stays = c == XFER_BARRIER || c == FULL_BARRIER;
      report(pending(cb) == stays && (stays || shape(cb).launches), names[c]);
      if (c == SUSPENDING) {
         draw(cb);
         PROC(CmdEndRendering)(cb);
         begin_pass(cb, FIRST, VK_RENDERING_RESUMING_BIT);
         draw(cb);
         PROC(CmdEndRendering)(cb);
      }
      finish(cb);
   }
}

/* Work between the passes still splits them. */
static void
check_copy_between(void)
{
   context = "copy between passes";
   struct shape s[2];
   for (int buffer = -1; buffer <= KEPT; ++buffer) {
      VkCommandBuffer cb = begin();
      pass(cb, FIRST);
      marker(cb, buffer, ALL, 0, 1);
      barrier(cb, ALL, ANY, ALL, ANY);
      copy(cb);
      marker(cb, buffer, ALL, 1, 2);
      barrier(cb, ALL, ANY, ALL, ANY);
      pass(cb, FIRST);
      s[buffer + 1] = shape(cb);
      print_shape(buffer < 0 ? "no markers" : "kept", &s[buffer + 1]);
      finish(cb);
   }
   report(s[0].renders == 2 && s[1].renders == 2, "two renders");
}

/* Record a marker in a secondary command buffer for a pass. */
static VkCommandBuffer
secondary_marker(unsigned index, uint32_t value)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const VkCommandBufferInheritanceRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkCommandBufferInheritanceInfo inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &rendering,
   };
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
      .pInheritanceInfo = &inheritance,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &info) == VK_SUCCESS);
   marker(cb, KEPT, TOP, index, value);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   return cb;
}

/* A marker inside a pass that continued the render before it comes after the
 * markers that are still pending. */
static void
check_in_pass(bool secondary)
{
   context = secondary ? "in a secondary in a pass" : "in a pass";
   VkCommandBuffer cb = begin();
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   struct hk_cs *first = pass(cb, FIRST);
   marker(cb, KEPT, ALL, 0, 1);
   barrier(cb, COLOR, COLOR_RW, COLOR, COLOR_RW);
   begin_pass(
      cb, FIRST,
      secondary ? VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT : 0);
   const bool merged = cmd->current_cs.gfx == first;
   report(pending(cb) == merged, merged ? "pending in the same render"
                                        : "written before the next render");
   draw(cb);
   VkCommandBuffer second = VK_NULL_HANDLE;
   if (secondary) {
      second = secondary_marker(1, 2);
      PROC(CmdExecuteCommands)(cb, 1, &second);
   } else {
      marker(cb, KEPT, TOP, 1, 2);
   }
   static const unsigned index[] = {0, 1};
   static const uint32_t value[] = {1, 2};
   report(
      !pending(cb) && queued_are(cmd->current_cs.post_gfx, KEPT,
                                 &index[!merged], &value[!merged], 1 + merged),
      "written in order");
   PROC(CmdEndRendering)(cb);
   report(shape(cb).renders == (merged ? 1 : 2), "no other render");
   finish(cb);
   if (second)
      PROC(FreeCommandBuffers)(device, pool, 1, &second);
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
      .synchronization2 = VK_TRUE,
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

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);
   const VkEventCreateInfo event_info = {
      .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
   };
   CHECK(PROC(CreateEvent)(device, &event_info, NULL, &event) == VK_SUCCESS);

   const VkBufferUsageFlags transfer =
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
   create_buffer(KEPT, MARKER_BYTES, transfer, VK_NULL_HANDLE);
   create_buffer(STORAGE, MARKER_BYTES,
                 transfer | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_NULL_HANDLE);
   create_buffer(SHARED, MARKER_BYTES, transfer, VK_NULL_HANDLE);
   create_buffer(SHARED_STORAGE, MARKER_BYTES / 2,
                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, buffer_memory[SHARED]);
   create_buffer(COPY, MARKER_BYTES * 2, transfer, VK_NULL_HANDLE);
   for (unsigned i = 0; i < NUM_TARGETS; ++i)
      create_target(i);

   check_same_target(true);
   check_same_target(false);
   check_other_target();
   check_chain();
   check_clear();
   check_discard();
   check_eligible();
   check_order();
   check_commands();
   check_copy_between();
   check_in_pass(false);
   check_in_pass(true);

   context = "teardown";
   for (unsigned i = 0; i < NUM_TARGETS; ++i) {
      PROC(DestroyImageView)(device, views[i], NULL);
      PROC(DestroyImage)(device, images[i], NULL);
      PROC(FreeMemory)(device, image_memory[i], NULL);
   }
   for (unsigned i = 0; i < NUM_BUFFERS; ++i)
      PROC(DestroyBuffer)(device, buffers[i], NULL);
   for (unsigned i = 0; i < NUM_BUFFERS; ++i)
      PROC(FreeMemory)(device, buffer_memory[i], NULL);
   PROC(DestroyEvent)(device, event, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
