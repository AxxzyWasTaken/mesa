/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Which passes process empty tiles because they resolve in the tile (run under
 * the no-op DRM shim, one run per chip).
 *
 * Only the last end-of-tile program of a pass resolves in the tile. If the
 * hardware runs out of tiler heap during the pass, it stores the samples and
 * goes on (a partial render). Tiles without geometry after that are skipped
 * unless the pass processes empty tiles, and the resolve target keeps whatever
 * was in its memory there.
 *
 * Begin passes through the API and look at their control stream. Where the
 * driver resolves in the tile it has to process empty tiles, whatever the load
 * op is and also where it clears with a draw. Passes that don't resolve must
 * still skip them.
 */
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

/* One colour of 4 bytes a sample, or two of 8: more than what G15 to G17P keep
 * in a tile that nothing covers, so they clear those with a draw. */
#define NARROW VK_FORMAT_R8G8B8A8_UNORM
#define WIDE   VK_FORMAT_R16G16B16A16_SFLOAT

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static struct target
create_target(VkFormat format, VkSampleCountFlagBits samples)
{
   struct target t;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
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
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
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

enum area { WHOLE, PART };
#define LOAD   VK_ATTACHMENT_LOAD_OP_LOAD
#define CLEAR  VK_ATTACHMENT_LOAD_OP_CLEAR
#define ANY    VK_ATTACHMENT_LOAD_OP_DONT_CARE
#define STORE  VK_ATTACHMENT_STORE_OP_STORE
#define DROP   VK_ATTACHMENT_STORE_OP_DONT_CARE

static const struct test {
   const char *name;
   VkFormat format;
   unsigned colors;
   VkAttachmentLoadOp load;
   VkAttachmentStoreOp store;
   bool resolve;
   enum area area;
   /* Without a resolve in the tile: does the pass still process empty tiles?
    * -1 if that depends on how the chip clears. */
   int otherwise;
} tests[] = {
   {"narrow, any, resolve", NARROW, 1, ANY, DROP, true, WHOLE, 0},
   {"narrow, any, store and resolve", NARROW, 1, ANY, STORE, true, WHOLE, 0},
   {"narrow, clear, resolve", NARROW, 1, CLEAR, DROP, true, WHOLE, 1},
   {"narrow, load, resolve", NARROW, 1, LOAD, DROP, true, WHOLE, 0},
   {"wide, any, resolve", WIDE, 2, ANY, DROP, true, WHOLE, 0},
   {"wide, clear, resolve", WIDE, 2, CLEAR, DROP, true, WHOLE, -1},
   {"narrow, any, resolve, part", NARROW, 1, ANY, DROP, true, PART, 0},
   {"narrow, clear, resolve, part", NARROW, 1, CLEAR, DROP, true, PART, -1},
   {"wide, clear, resolve, part", WIDE, 2, CLEAR, DROP, true, PART, -1},
   /* Nothing resolves: visiting tiles without geometry would only cost. */
   {"narrow, any, store", NARROW, 1, ANY, STORE, false, WHOLE, 0},
   {"narrow, load, store", NARROW, 1, LOAD, STORE, false, WHOLE, 0},
   {"wide, any, store", WIDE, 2, ANY, STORE, false, WHOLE, 0},
};

static bool
check_pass(VkCommandPool pool, const struct test *t,
           VkSampleCountFlagBits samples)
{
   const enum agx_chip chip = dev->dev.chip;
   struct target ms[2], one[2];
   VkRenderingAttachmentInfo att[2];
   for (unsigned i = 0; i < t->colors; ++i) {
      ms[i] = create_target(t->format, samples);
      one[i] = create_target(t->format, VK_SAMPLE_COUNT_1_BIT);
      att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ms[i].view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .resolveMode =
            t->resolve ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE,
         .resolveImageView = t->resolve ? one[i].view : VK_NULL_HANDLE,
         .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = t->load,
         .storeOp = t->store,
         .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
      };
   }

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
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = t->area == PART
                       ? (VkRect2D){{40, 24}, {SIZE / 2, SIZE / 2}}
                       : (VkRect2D){{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = t->colors,
      .pColorAttachments = att,
   };
   PROC(CmdBeginRendering)(cb, &info);

   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   CHECK(!vk_command_buffer_has_error(&cmd->vk) && cmd->current_cs.gfx);
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   const bool in_tile =
      render->g17p_direct_color_resolve || render->agx2_resolve_mask;
   const bool empty = cmd->current_cs.gfx->cr.process_empty_tiles;

   int want = in_tile ? 1 : t->otherwise;
   /* HAL300 can't keep the resolve target's pixels outside of the render area,
    * so it must not visit the tiles there. */
   if (in_tile && t->area == PART && agx_chip_hal300_path(chip))
      want = t->load == LOAD;
   const bool ok = (t->resolve || !in_tile) && (want < 0 || empty == want);
   printf("%s %ux %-32s resolves %s, empty tiles %s%s\n", agx_chip_name(chip),
          samples, t->name, in_tile ? "in the tile" : "not in the tile",
          empty ? "processed" : "skipped", ok ? "" : "   WRONG");
   failures += !ok;

   PROC(CmdEndRendering)(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   for (unsigned i = 0; i < t->colors; ++i) {
      destroy_target(&ms[i]);
      destroy_target(&one[i]);
   }
   return in_tile;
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

   unsigned narrow = 0;
   for (unsigned samples = 2; samples <= 4; samples *= 2) {
      for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
         context = tests[i].name;
         const bool in_tile = check_pass(pool, &tests[i], samples);
         narrow += in_tile && tests[i].format == NARROW;
      }
   }
   /* The checks above mean nothing if the driver never resolves in the tile. */
   context = "no narrow pass resolves in the tile";
   CHECK(narrow);

   context = "teardown";
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
