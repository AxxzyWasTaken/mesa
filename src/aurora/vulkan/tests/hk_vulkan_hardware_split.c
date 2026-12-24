/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A render pass must look the same if the hardware renders it in pieces.
 *
 * The geometry of a pass waits in the tiler heap until it is rendered. If a
 * pass has more than fits, the hardware renders what it has so far, and then
 * goes on. In between, the attachments are stored to memory and loaded again.
 * A tile that no geometry has reached by then must have what the pass cleared
 * it to, not what was in memory before the pass, even if the pass never stores
 * that attachment. And what the pass must not touch has to stay in memory.
 *
 * Before each pass all its attachments are filled with other values, in a
 * submission of its own. The pass then draws over the left half of the picture:
 * a rectangle, and on it enough small triangles to fill the heap. Only after
 * that it draws into the right half, which has four bands. The second one gets
 * a rectangle ("drawn late"). The third one gets a small triangle in the corner
 * of every 16x16 pixels, and nothing is drawn into the other two. If depth was
 * cleared, the late draws only pass the test where the clear is, and not where
 * older depth or that of another draw is. If stencil was cleared, all draws
 * only pass where the clear is.
 *
 * At the end compute shaders compare what is in memory, sample by sample. They
 * leave out the pixels on the edge of a small triangle.
 *
 * Every pass first runs with few triangles. That must be right on every device,
 * and nothing may split it. Then it runs with many. The proof that the hardware
 * has split it is a vertex that finds a word in a buffer that only a fragment
 * of the same pass writes. This word counts up, so the vertices also show in
 * how many pieces the pass was at least.
 *
 * The passes, with several samples unless a line says otherwise. "Unstored"
 * means cleared and not stored. Colors are loaded and stored, if nothing else
 * is said:
 *   depth                  unstored depth; also with one sample
 *   depth-wide             the same with a color of 16 bytes a sample
 *   depth-two-colors       the same with two colors of 8 bytes a sample
 *   depth-part             depth-wide with a render area smaller than the
 *                          image; outside of it, depth has to stay as well
 *   depth-last-layer       four layers; nothing is drawn into the last one
 *                          until the late draws
 *   depth-first-layer      the same with the first one
 *   depth-last-layer-stored, depth-first-layer-stored
 *                          the same with depth that is stored
 *   stencil                unstored stencil
 *   read-color             the late draw reads an unstored color in the pass
 *   read-color-depth       the same with depth that is loaded and stored
 *   read-wide-color        the late draw reads an unstored color of 16 bytes a
 *                          sample; the other color is cleared and stored
 *   read-second-half       the same with two colors of 8 bytes a sample
 *   read-loaded-color      the late draw reads a color that is loaded and not
 *                          stored; depth is unstored
 *   kept-color             a color with load and store operation NONE; depth is
 *                          unstored
 *   kept-stencil           stencil with load and store operation NONE, which
 *                          two draws test; depth is unstored
 *   three-colors           a color that is cleared and stored and that nothing
 *                          draws into, and an unstored one that the late draw
 *                          reads
 *   stored, stored-wide, stored-two-colors
 *                          color and depth are cleared and stored
 *   resolved               two colors that are cleared and only resolved; depth
 *                          is cleared and stored
 *
 * On chips that need it, the driver asks the kernel for this with
 * DRM_AURORA_RENDER_SPLIT_EMPTY_TILES. The first lines say whether the kernel
 * has that flag. Without it some passes can be wrong when the hardware splits
 * them. It is a plain Vulkan program: no window, and nothing stays installed.
 *
 * It can be built without the rest of Mesa:
 *   gcc -Iinclude -o hk-vulkan-hardware-split \
 *      src/aurora/vulkan/tests/hk_vulkan_hardware_split.c -lvulkan
 *
 * The driver itself splits a pass where the kind of depth bias changes. With
 * --driver-split that happens before the late draws of every pass, which then
 * only runs with few triangles. The bias is 0. The program can't prove this
 * split, but AURORA_MESA_DEBUG=perf makes the driver say so.
 *
 * The no-op DRM shim draws nothing. With --shim the test only records and
 * submits the passes.
 *
 * Usage: hk-vulkan-hardware-split [--shim] [--driver-split] [--triangles N]
 *                                 [PASS...]
 *        N is for a pass with many triangles, 48000000 by default.
 * Exit status 0 = pass, 1 = fail, 77 = not supported on this device. It is also
 * 0 if the device can't run some of the passes; the last line says how many.
 */
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "drm-uapi/aurora_drm.h"

#include "hk_vulkan_hardware_split_shaders.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL line %d: %s = %d\n", __LINE__, #call, r_);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define RGBA8 VK_FORMAT_R8G8B8A8_UNORM
#define HALF  VK_FORMAT_R16G16B16A16_SFLOAT
#define FULL  VK_FORMAT_R32G32B32A32_SFLOAT
#define D32   VK_FORMAT_D32_SFLOAT
#define S8    VK_FORMAT_S8_UINT
#define D32S8 VK_FORMAT_D32_SFLOAT_S8_UINT

/* What a pass does with an attachment. */
enum use {
   UNUSED,
   LOADED,          /* and stored */
   LOADED_UNSTORED,
   CLEARED,         /* and stored */
   CLEARED_UNSTORED,
   RESOLVED,        /* cleared, and only its resolved image is stored */
   KEPT,            /* load and store operation NONE */
};

#define MAX_COLORS 3

static const struct test {
   const char *name;
   struct {
      VkFormat format;
      enum use use;
   } color[MAX_COLORS];
   VkFormat zs_format;
   enum use depth, stencil;
   VkSampleCountFlags samples;
   /* The draws write the first color only, or the first two. */
   bool draws_two;
   /* The render area is smaller than the images. */
   bool part;
   /* Four layers. Nothing is drawn into this one before the late draws. */
   enum { ONE_LAYER, FIRST_LAYER, LAST_LAYER } empty;
   /* The late draw reads this color and writes it to the first one. */
   unsigned reads;
} tests[] = {
   {"depth", {{RGBA8, LOADED}}, D32, CLEARED_UNSTORED, .samples = 1 | 2 | 4},
   {"depth-wide", {{FULL, LOADED}}, D32, CLEARED_UNSTORED,
    .samples = 1 | 2 | 4},
   {"depth-two-colors", {{HALF, LOADED}, {HALF, LOADED}}, D32,
    CLEARED_UNSTORED, .samples = 2 | 4, .draws_two = true},
   {"depth-part", {{FULL, LOADED}}, D32, CLEARED_UNSTORED, .samples = 2 | 4,
    .part = true},
   {"depth-last-layer", {{RGBA8, LOADED}}, D32, CLEARED_UNSTORED,
    .samples = 1 | 4, .empty = LAST_LAYER},
   {"depth-first-layer", {{RGBA8, LOADED}}, D32, CLEARED_UNSTORED,
    .samples = 1 | 4, .empty = FIRST_LAYER},
   {"depth-last-layer-stored", {{RGBA8, LOADED}}, D32, CLEARED, .samples = 4,
    .empty = LAST_LAYER},
   {"depth-first-layer-stored", {{RGBA8, LOADED}}, D32, CLEARED, .samples = 4,
    .empty = FIRST_LAYER},
   {"stencil", {{RGBA8, LOADED}}, S8, .stencil = CLEARED_UNSTORED,
    .samples = 2 | 4},
   {"read-color", {{RGBA8, LOADED}, {RGBA8, CLEARED_UNSTORED}},
    .samples = 2 | 4, .reads = 1},
   {"read-color-depth", {{RGBA8, LOADED}, {RGBA8, CLEARED_UNSTORED}}, D32,
    LOADED, .samples = 4, .reads = 1},
   {"read-wide-color", {{RGBA8, CLEARED}, {FULL, CLEARED_UNSTORED}},
    .samples = 2 | 4, .reads = 1},
   {"read-second-half", {{HALF, CLEARED}, {HALF, CLEARED_UNSTORED}},
    .samples = 2 | 4, .reads = 1},
   {"read-loaded-color", {{RGBA8, LOADED}, {FULL, LOADED_UNSTORED}}, D32,
    CLEARED_UNSTORED, .samples = 2 | 4, .reads = 1},
   {"kept-color", {{RGBA8, LOADED}, {FULL, KEPT}}, D32, CLEARED_UNSTORED,
    .samples = 2 | 4},
   {"kept-stencil", {{RGBA8, LOADED}}, D32S8, CLEARED_UNSTORED, KEPT,
    .samples = 2 | 4},
   {"three-colors",
    {{RGBA8, LOADED}, {RGBA8, CLEARED}, {RGBA8, CLEARED_UNSTORED}},
    .samples = 2 | 4, .reads = 2},
   {"stored", {{RGBA8, CLEARED}}, D32, CLEARED, .samples = 1 | 2 | 4},
   {"stored-wide", {{FULL, CLEARED}}, D32, CLEARED, .samples = 2 | 4},
   {"stored-two-colors", {{HALF, CLEARED}, {HALF, CLEARED}}, D32, CLEARED,
    .samples = 2 | 4, .draws_two = true},
   {"resolved", {{HALF, RESOLVED}, {HALF, RESOLVED}}, D32, CLEARED,
    .samples = 2 | 4, .draws_two = true},
};

static const struct {
   unsigned width, height;
} sizes[] = {{64, 128}, {512, 512}, {2048, 2048}};

#define FEW_TRIANGLES 300

/* The same as in hk_vulkan_hardware_split.glsl */
enum shape { RECTANGLE, TRIANGLES, SPECKS };
struct push {
   uint32_t size[2];
   uint32_t from[2], to[2];
   uint32_t shape;
   uint32_t look;
   uint32_t triangles;
   uint32_t part;
   float zero;
   float scale;
   float depth;
};
struct seen {
   uint32_t ran;
   uint32_t parts;
};

/* A pass draws its triangles in this many parts. After each part a triangle's
 * fragments write the part's number for the vertices of the next ones. */
#define PARTS 16

/* The same as in hk_vulkan_hardware_split.comp */
enum where {
   DRAWN,
   DRAWN_LATE,
   OTHER_LATE, /* the small triangles, and the layer that was empty */
   NOT_DRAWN,
   OUTSIDE,
   NUM_WHERE,
};
static const char *const where_name[] = {
   "drawn", "drawn late", "other late draws", "not drawn",
   "outside the render area",
};
struct check {
   float want[NUM_WHERE][4];
   uint32_t size[2];
   uint32_t area[2];
   float per_layer;
   float scale;
   uint32_t samples;
   uint32_t components;
   uint32_t check;
   uint32_t late_layer;
   uint32_t only_outside;
};
struct result {
   uint32_t wrong[NUM_WHERE];
   uint32_t checked;
   uint32_t first;
   uint32_t pad;
   float got[4];
};

/* The colors, and depth or stencil */
#define MAX_CHECKS (MAX_COLORS + 1)

struct buffer {
   VkBuffer buffer;
   VkDeviceMemory memory;
   void *map;
};

struct image {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView attachment;
   VkImageView sampled;
};

enum pipeline { DRAW, DRAW_AND_TELL, DRAW_READ, TEST_STENCIL, NUM_PIPELINES };

static VkPhysicalDevice pdev;
static VkDevice dev;
static uint32_t queue_family;
static bool has_none;
static bool shim;
static bool driver_split;

static VkDeviceMemory
allocate(const VkMemoryRequirements *req, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t type = 0;
   while (type < mp.memoryTypeCount &&
          (!(req->memoryTypeBits & (1u << type)) ||
           (mp.memoryTypes[type].propertyFlags & flags) != flags))
      ++type;
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req->size,
         .memoryTypeIndex = type,
      },
      NULL, &memory));
   return memory;
}

static struct buffer
create_buffer(VkDeviceSize size)
{
   struct buffer b;
   CHECK(vkCreateBuffer(dev,
                        &(VkBufferCreateInfo){
                           .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                           .size = size,
                           .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        },
                        NULL, &b.buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, b.buffer, &req);
   b.memory = allocate(&req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   CHECK(vkBindBufferMemory(dev, b.buffer, b.memory, 0));
   CHECK(vkMapMemory(dev, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map));
   memset(b.map, 0, size);
   return b;
}

static void
destroy_buffer(struct buffer *b)
{
   vkDestroyBuffer(dev, b->buffer, NULL);
   vkFreeMemory(dev, b->memory, NULL);
}

static VkImageUsageFlags
image_usage(VkImageAspectFlags aspects)
{
   return VK_IMAGE_USAGE_SAMPLED_BIT |
          (aspects & VK_IMAGE_ASPECT_COLOR_BIT
              ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
              : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
}

static VkImageView
create_view(VkImage image, VkFormat format, VkImageAspectFlags aspects,
            unsigned layers)
{
   VkImageView view;
   CHECK(vkCreateImageView(dev,
                           &(VkImageViewCreateInfo){
                              .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                              .image = image,
                              .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                              .format = format,
                              .subresourceRange = {aspects, 0, 1, 0, layers},
                           },
                           NULL, &view));
   return view;
}

/* sampled: the one of the aspects that is compared at the end */
static struct image
create_image(VkFormat format, VkImageAspectFlags aspects,
             VkImageAspectFlags sampled, VkExtent3D extent, unsigned layers,
             VkSampleCountFlagBits samples, VkImageUsageFlags usage)
{
   struct image i;
   CHECK(vkCreateImage(dev,
                       &(VkImageCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = format,
                          .extent = extent,
                          .mipLevels = 1,
                          .arrayLayers = layers,
                          .samples = samples,
                          .tiling = VK_IMAGE_TILING_OPTIMAL,
                          .usage = image_usage(aspects) | usage,
                       },
                       NULL, &i.image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, i.image, &req);
   i.memory = allocate(&req, 0);
   CHECK(vkBindImageMemory(dev, i.image, i.memory, 0));
   i.attachment = create_view(i.image, format, aspects, layers);
   i.sampled = create_view(i.image, format, sampled, layers);
   return i;
}

static void
destroy_image(struct image *i)
{
   vkDestroyImageView(dev, i->attachment, NULL);
   vkDestroyImageView(dev, i->sampled, NULL);
   vkDestroyImage(dev, i->image, NULL);
   vkFreeMemory(dev, i->memory, NULL);
}

static VkShaderModule
create_module(const uint32_t *code, size_t size)
{
   VkShaderModule m;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size,
         .pCode = code,
      },
      NULL, &m));
   return m;
}
#define MODULE(name) create_module(name, sizeof(name))

static VkAttachmentLoadOp
load_op(enum use use)
{
   switch (use) {
   case LOADED:
   case LOADED_UNSTORED:
      return VK_ATTACHMENT_LOAD_OP_LOAD;
   case CLEARED:
   case CLEARED_UNSTORED:
   case RESOLVED:
      return VK_ATTACHMENT_LOAD_OP_CLEAR;
   case KEPT:
      return VK_ATTACHMENT_LOAD_OP_NONE_EXT;
   default:
      return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
   }
}

static VkAttachmentStoreOp
store_op(enum use use)
{
   switch (use) {
   case LOADED:
   case CLEARED:
      return VK_ATTACHMENT_STORE_OP_STORE;
   case KEPT:
      return VK_ATTACHMENT_STORE_OP_NONE;
   default:
      return VK_ATTACHMENT_STORE_OP_DONT_CARE;
   }
}

static unsigned
num_colors(const struct test *t)
{
   unsigned n = 0;
   while (n < MAX_COLORS && t->color[n].use)
      ++n;
   return n;
}

/* The attachments are the colors, then depth and stencil, then the images that
 * the colors are resolved to. The pass that fills them clears and stores all.
 */
static VkRenderPass
create_render_pass(const struct test *t, VkSampleCountFlagBits samples,
                   bool fill)
{
   const unsigned colors = num_colors(t);
   VkAttachmentDescription attachments[2 * MAX_COLORS + 1];
   VkAttachmentReference color_refs[MAX_COLORS], resolve_refs[MAX_COLORS];
   VkAttachmentReference zs_ref = {0}, input_ref = {0};
   uint32_t count = 0;

   for (unsigned i = 0; i < colors; ++i) {
      color_refs[i] =
         (VkAttachmentReference){count, VK_IMAGE_LAYOUT_GENERAL};
      attachments[count++] = (VkAttachmentDescription){
         .format = t->color[i].format,
         .samples = samples,
         .loadOp = load_op(t->color[i].use),
         .storeOp = store_op(t->color[i].use),
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
   }
   if (t->zs_format) {
      zs_ref = (VkAttachmentReference){count, VK_IMAGE_LAYOUT_GENERAL};
      attachments[count++] = (VkAttachmentDescription){
         .format = t->zs_format,
         .samples = samples,
         .loadOp = load_op(t->depth),
         .storeOp = store_op(t->depth),
         .stencilLoadOp = load_op(t->stencil),
         .stencilStoreOp = store_op(t->stencil),
      };
   }
   for (unsigned i = 0; i < count; ++i) {
      if (fill) {
         attachments[i].loadOp = attachments[i].stencilLoadOp =
            VK_ATTACHMENT_LOAD_OP_CLEAR;
         attachments[i].storeOp = attachments[i].stencilStoreOp =
            VK_ATTACHMENT_STORE_OP_STORE;
      }
      attachments[i].initialLayout =
         fill ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
      attachments[i].finalLayout = VK_IMAGE_LAYOUT_GENERAL;
   }
   const bool resolved = t->color[0].use == RESOLVED;
   for (unsigned i = 0; resolved && i < colors; ++i) {
      resolve_refs[i] =
         (VkAttachmentReference){count, VK_IMAGE_LAYOUT_GENERAL};
      attachments[count++] = (VkAttachmentDescription){
         .format = t->color[i].format,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
   }
   if (t->reads)
      input_ref = color_refs[t->reads];

   VkRenderPass pass;
   CHECK(vkCreateRenderPass(
      dev,
      &(VkRenderPassCreateInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = count,
         .pAttachments = attachments,
         .subpassCount = 1,
         .pSubpasses =
            &(VkSubpassDescription){
               .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
               .inputAttachmentCount = !!t->reads,
               .pInputAttachments = &input_ref,
               .colorAttachmentCount = colors,
               .pColorAttachments = color_refs,
               .pResolveAttachments = resolved ? resolve_refs : NULL,
               .pDepthStencilAttachment = t->zs_format ? &zs_ref : NULL,
            },
         .dependencyCount = 1,
         .pDependencies =
            &(VkSubpassDependency){
               .srcSubpass = 0,
               .dstSubpass = VK_SUBPASS_EXTERNAL,
               .srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
               .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
               .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
            },
      },
      NULL, &pass));
   return pass;
}

static VkPipeline
create_pipeline(const struct test *t, enum pipeline kind,
                VkSampleCountFlagBits samples, VkRenderPass pass,
                VkPipelineLayout layout, VkExtent3D size, VkExtent2D area,
                VkShaderModule vert, VkShaderModule frag)
{
   const VkBool32 tell = kind == DRAW_AND_TELL;
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vert,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = frag,
         .pName = "main",
         .pSpecializationInfo =
            &(VkSpecializationInfo){
               .mapEntryCount = kind != DRAW_READ,
               .pMapEntries = &(VkSpecializationMapEntry){0, 0, sizeof(tell)},
               .dataSize = sizeof(tell),
               .pData = &tell,
            },
      },
   };
   VkPipelineColorBlendAttachmentState blend[MAX_COLORS] = {0};
   if (kind != TEST_STENCIL)
      blend[0].colorWriteMask = 0xf;
   if (t->draws_two)
      blend[1].colorWriteMask = blend[0].colorWriteMask;
   const VkStencilOpState stencil = {
      .compareOp = VK_COMPARE_OP_EQUAL,
      .compareMask = 0xff,
      .reference = 1,
   };

   VkPipeline p;
   CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .stageCount = ARRAY_SIZE(stages),
         .pStages = stages,
         .pVertexInputState =
            &(VkPipelineVertexInputStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            },
         .pInputAssemblyState =
            &(VkPipelineInputAssemblyStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
               .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            },
         .pViewportState =
            &(VkPipelineViewportStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
               .viewportCount = 1,
               .pViewports =
                  &(VkViewport){0, 0, size.width, size.height, 0, 1},
               .scissorCount = 1,
               .pScissors = &(VkRect2D){{0, 0}, area},
            },
         .pRasterizationState =
            &(VkPipelineRasterizationStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .depthBiasEnable = driver_split,
               .lineWidth = 1,
            },
         .pMultisampleState =
            &(VkPipelineMultisampleStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = samples,
            },
         .pDepthStencilState =
            &(VkPipelineDepthStencilStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
               .depthTestEnable = t->depth && kind != TEST_STENCIL,
               .depthWriteEnable = true,
               .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
               .stencilTestEnable =
                  t->stencil == CLEARED_UNSTORED || kind == TEST_STENCIL,
               .front = stencil,
               .back = stencil,
            },
         .pColorBlendState =
            &(VkPipelineColorBlendStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .attachmentCount = num_colors(t),
               .pAttachments = blend,
            },
         .pDynamicState =
            &(VkPipelineDynamicStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
               .dynamicStateCount = driver_split,
               .pDynamicStates = &(VkDynamicState){VK_DYNAMIC_STATE_DEPTH_BIAS},
            },
         .layout = layout,
         .renderPass = pass,
      },
      NULL, &p));
   return p;
}

/* The values of a color: what is in memory before the pass, what the pass
 * clears it to, and what the draws write (hk_vulkan_hardware_split.frag). */
static float
old_color(unsigned color, unsigned channel)
{
   return 41 + 4 * color + channel;
}

static float
clear_color(unsigned color, unsigned channel)
{
   return 1 + 4 * color + channel;
}

static float
drawn_color(unsigned color, unsigned channel)
{
   return 11 + 10 * color + channel;
}

#define DRAWN_PER_LAYER 16

/* A pass that clears depth finds a nearer one in memory, so that a draw fails
 * where it sees that. The late draws are farther away than the others, so they
 * also fail where they see the depth of those. */
#define CLEAR_DEPTH  1.0f
#define LOADED_DEPTH 0.875f
#define LATE_DEPTH   0.75f
#define DRAWN_DEPTH  0.5f
#define OLD_DEPTH    0.25f

static float
old_depth(const struct test *t)
{
   return t->depth == LOADED ? LOADED_DEPTH : OLD_DEPTH;
}

/* The draws pass where stencil is 1. */
#define CLEAR_STENCIL 1
#define OLD_STENCIL   77

static bool
is_cleared(enum use use)
{
   return load_op(use) == VK_ATTACHMENT_LOAD_OP_CLEAR;
}

struct recording {
   VkCommandBuffer cb;
   VkPipelineLayout layout;
   const VkPipeline *pipelines;
   struct push push;
};

static void
draw(struct recording *r, enum pipeline pipeline, unsigned vertices,
     unsigned first_vertex, unsigned first_layer, unsigned layers)
{
   vkCmdBindPipeline(r->cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                     r->pipelines[pipeline]);
   vkCmdPushConstants(r->cb, r->layout,
                      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                      0, sizeof(r->push), &r->push);
   vkCmdDraw(r->cb, vertices, layers, first_vertex, first_layer);
}

static void
draw_rectangle(struct recording *r, enum pipeline pipeline, VkRect2D rect,
               unsigned first_layer, unsigned layers)
{
   r->push.shape = RECTANGLE;
   r->push.from[0] = rect.offset.x;
   r->push.from[1] = rect.offset.y;
   r->push.to[0] = rect.offset.x + rect.extent.width;
   r->push.to[1] = rect.offset.y + rect.extent.height;
   draw(r, pipeline, 6, 0, first_layer, layers);
}

/* The kind of depth bias belongs to the whole render, so the driver splits a
 * pass where it changes. */
static void
set_depth_bias(VkCommandBuffer cb, VkDepthBiasRepresentationEXT kind)
{
   if (!driver_split)
      return;

   const PFN_vkCmdSetDepthBias2EXT set =
      (PFN_vkCmdSetDepthBias2EXT)vkGetDeviceProcAddr(dev,
                                                     "vkCmdSetDepthBias2EXT");
   const VkDepthBiasRepresentationInfoEXT representation = {
      .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT,
      .depthBiasRepresentation = kind,
   };
   set(cb, &(VkDepthBiasInfoEXT){
              .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT,
              .pNext = &representation,
           });
}

static void
record_draws(struct recording *r, const struct test *t, unsigned layers,
             unsigned triangles)
{
   const uint32_t w = r->push.size[0], h = r->push.size[1];
   const VkRect2D left_half = {{0, 0}, {w / 2, h}};
   const VkRect2D second_band = {{w / 2, h / 4}, {w / 2, h / 4}};
   /* The layers that are drawn into from the beginning */
   const unsigned first = t->empty == FIRST_LAYER;
   const unsigned count = layers - (t->empty != ONE_LAYER);

   set_depth_bias(
      r->cb, VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT);
   r->push.depth = DRAWN_DEPTH;
   if (t->stencil == KEPT)
      draw_rectangle(r, TEST_STENCIL, left_half, 0, layers);

   r->push.part = 1;
   draw_rectangle(r, DRAW_AND_TELL, left_half, first, count);

   const unsigned per_part = triangles / count / PARTS;
   r->push.shape = TRIANGLES;
   r->push.triangles = per_part * PARTS;
   for (unsigned i = 0; i < PARTS; ++i) {
      r->push.look = 1;
      draw(r, DRAW, 3 * per_part, 3 * i * per_part, first, count);
      r->push.look = 0;
      r->push.part = i + 2;
      draw(r, DRAW_AND_TELL, 3, 0, first, count);
   }

   /* The late draws */
   set_depth_bias(r->cb, VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT);
   r->push.depth = LATE_DEPTH;
   if (t->empty)
      draw_rectangle(r, DRAW, left_half, first ? 0 : layers - 1, 1);
   if (t->stencil == KEPT)
      draw_rectangle(r, TEST_STENCIL, left_half, 0, layers);
   draw_rectangle(r, t->reads ? DRAW_READ : DRAW, second_band, 0, layers);
   r->push.shape = SPECKS;
   draw(r, DRAW, 3 * (w / 32) * (h / 64), 0, 0, layers);
}

/* What the pass has to leave in a color. */
static struct check
check_color(const struct test *t, unsigned color)
{
   struct check c = {.components = 4};
   const enum use use = t->color[color].use;
   const bool drawn = color == 0 || (color == 1 && t->draws_two);
   for (unsigned i = 0; i < 4; ++i) {
      const float before =
         is_cleared(use) ? clear_color(color, i) : old_color(color, i);
      c.want[OUTSIDE][i] = old_color(color, i);
      c.want[NOT_DRAWN][i] = before;
      c.want[DRAWN][i] = drawn ? drawn_color(color, i) : before;
      c.want[DRAWN_LATE][i] = c.want[OTHER_LATE][i] = c.want[DRAWN][i];
      if (drawn && t->reads) {
         c.want[DRAWN_LATE][i] = is_cleared(t->color[t->reads].use)
                                    ? clear_color(t->reads, i)
                                    : old_color(t->reads, i);
      }
   }
   c.per_layer = drawn ? DRAWN_PER_LAYER : 0;
   return c;
}

static struct check
check_depth(const struct test *t)
{
   struct check c = {.components = 1};
   c.want[OUTSIDE][0] = old_depth(t);
   c.want[NOT_DRAWN][0] = is_cleared(t->depth) ? CLEAR_DEPTH : old_depth(t);
   c.want[DRAWN][0] = DRAWN_DEPTH;
   c.want[DRAWN_LATE][0] = c.want[OTHER_LATE][0] = LATE_DEPTH;
   return c;
}

static struct check
check_kept_stencil(void)
{
   struct check c = {.components = 1};
   for (unsigned i = 0; i < NUM_WHERE; ++i)
      c.want[i][0] = OLD_STENCIL;
   return c;
}

static void
submit_and_wait(VkQueue queue, VkCommandBuffer cb, const char *name)
{
   VkFence fence;
   CHECK(vkCreateFence(dev,
                       &(VkFenceCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                       },
                       NULL, &fence));
   CHECK(vkQueueSubmit(queue, 1,
                       &(VkSubmitInfo){
                          .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                          .commandBufferCount = 1,
                          .pCommandBuffers = &cb,
                       },
                       fence));
   const VkResult r = vkWaitForFences(dev, 1, &fence, true, 60000000000ull);
   if (r != VK_SUCCESS) {
      printf("FAIL %s: the GPU did not finish: %d\n", name, r);
      exit(1);
   }
   vkDestroyFence(dev, fence, NULL);
}

static VkCommandBuffer
begin_command_buffer(VkCommandPool pool)
{
   VkCommandBuffer cb;
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .commandBufferCount = 1,
      },
      &cb));
   CHECK(vkBeginCommandBuffer(
      cb, &(VkCommandBufferBeginInfo){
             .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
             .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
          }));
   return cb;
}

static VkDescriptorSetLayout
create_set_layout(VkDescriptorType first, VkDescriptorType second,
                  VkShaderStageFlags stages)
{
   VkDescriptorSetLayout layout;
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings =
            (VkDescriptorSetLayoutBinding[]){
               {0, first, 1, stages},
               {1, second, 1, stages & ~VK_SHADER_STAGE_VERTEX_BIT},
            },
      },
      NULL, &layout));
   return layout;
}

static VkPipelineLayout
create_layout(VkDescriptorSetLayout set, VkShaderStageFlags stages, size_t size)
{
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &set,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = &(VkPushConstantRange){stages, 0, size},
      },
      NULL, &layout));
   return layout;
}

static VkDescriptorSet
create_set(VkDescriptorPool pool, VkDescriptorSetLayout layout)
{
   VkDescriptorSet set;
   CHECK(vkAllocateDescriptorSets(
      dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &layout,
      },
      &set));
   return set;
}

static void
write_set(VkDescriptorSet set, unsigned binding, VkDescriptorType type,
          VkBuffer buffer, VkImageView view)
{
   vkUpdateDescriptorSets(
      dev, 1,
      &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .dstBinding = binding,
         .descriptorCount = 1,
         .descriptorType = type,
         .pBufferInfo = &(VkDescriptorBufferInfo){buffer, 0, VK_WHOLE_SIZE},
         .pImageInfo =
            &(VkDescriptorImageInfo){
               .imageView = view,
               .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            },
      },
      0, NULL);
}

/* The heap grows while a pass runs, and the next pass keeps it. A new device
 * starts with a small one. */
static VkQueue
create_device(void)
{
   const char *extensions[2];
   uint32_t num_extensions = 0;
   if (has_none)
      extensions[num_extensions++] = VK_EXT_LOAD_STORE_OP_NONE_EXTENSION_NAME;
   if (driver_split)
      extensions[num_extensions++] = VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME;
   VkPhysicalDeviceDepthBiasControlFeaturesEXT bias = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT,
      .depthBiasControl = true,
      .floatRepresentation = true,
   };
   const VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = driver_split ? &bias : NULL,
      .shaderOutputLayer = true,
   };
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &vk12,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueFamilyIndex = queue_family,
               .queueCount = 1,
               .pQueuePriorities = &(float){1},
            },
         .enabledExtensionCount = num_extensions,
         .ppEnabledExtensionNames = extensions,
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){
               .independentBlend = true,
               .sampleRateShading = true,
               .vertexPipelineStoresAndAtomics = true,
               .fragmentStoresAndAtomics = true,
            },
      },
      NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, queue_family, 0, &queue);
   return queue;
}

/* Runs one pass on a new device. Returns whether it did what it has to. */
static bool
run(const struct test *t, VkSampleCountFlagBits samples, unsigned width,
    unsigned height, unsigned triangles)
{
   const VkQueue queue = create_device();
   const bool many = triangles != FEW_TRIANGLES;
   const unsigned colors = num_colors(t), layers = t->empty ? 4 : 1;
   const bool resolved = t->color[0].use == RESOLVED;
   const VkExtent3D size = {width, height, 1};
   const VkExtent2D area = {
      t->part ? width * 3 / 4 - 4 : width,
      t->part ? height * 7 / 8 - 4 : height,
   };
   /* So that a color with 8 bits a channel has the same whole numbers */
   const float scale = t->color[0].format == RGBA8 ? 255 : 1;

   /* The images, in the order of the attachments */
   struct image images[2 * MAX_COLORS + 1];
   VkImageView views[ARRAY_SIZE(images)];
   VkClearValue old[ARRAY_SIZE(images)] = {0};
   VkClearValue clear[ARRAY_SIZE(images)] = {0};
   unsigned num_images = 0;
   for (unsigned i = 0; i < colors; ++i) {
      for (unsigned k = 0; k < 4; ++k) {
         old[i].color.float32[k] = old_color(i, k) / scale;
         clear[i].color.float32[k] = clear_color(i, k) / scale;
      }
      images[num_images++] = create_image(
         t->color[i].format, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_ASPECT_COLOR_BIT, size, layers, samples,
         i && i == t->reads ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT : 0);
   }
   if (t->zs_format) {
      const VkImageAspectFlags depth =
         t->depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0;
      const VkImageAspectFlags stencil =
         t->stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0;
      old[num_images].depthStencil = (VkClearDepthStencilValue){
         old_depth(t), t->stencil == KEPT ? OLD_STENCIL : 0};
      clear[num_images].depthStencil =
         (VkClearDepthStencilValue){CLEAR_DEPTH, CLEAR_STENCIL};
      images[num_images++] =
         create_image(t->zs_format, depth | stencil, stencil ? stencil : depth,
                      size, layers, samples, 0);
   }
   for (unsigned i = 0; resolved && i < colors; ++i) {
      images[num_images++] = create_image(
         t->color[i].format, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_ASPECT_COLOR_BIT, size, layers, VK_SAMPLE_COUNT_1_BIT, 0);
   }
   for (unsigned i = 0; i < num_images; ++i)
      views[i] = images[i].attachment;

   const VkRenderPass fill = create_render_pass(t, samples, true);
   const VkRenderPass pass = create_render_pass(t, samples, false);
   VkFramebuffer framebuffer;
   CHECK(vkCreateFramebuffer(
      dev,
      &(VkFramebufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = pass,
         .attachmentCount = num_images,
         .pAttachments = views,
         .width = width,
         .height = height,
         .layers = layers,
      },
      NULL, &framebuffer));

   struct buffer seen_buffer = create_buffer(sizeof(struct seen));
   struct buffer result_buffer =
      create_buffer(MAX_CHECKS * sizeof(struct result));
   const volatile struct seen *seen = seen_buffer.map;
   struct result *results = result_buffer.map;
   for (unsigned i = 0; i < MAX_CHECKS; ++i)
      results[i].first = UINT32_MAX;

   VkDescriptorPool descriptor_pool;
   CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1 + MAX_CHECKS,
         .poolSizeCount = 3,
         .pPoolSizes =
            (VkDescriptorPoolSize[]){
               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 + MAX_CHECKS},
               {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1},
               {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, MAX_CHECKS},
            },
      },
      NULL, &descriptor_pool));
   const VkShaderStageFlags graphics =
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   const VkDescriptorSetLayout draw_set_layout =
      create_set_layout(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, graphics);
   const VkDescriptorSetLayout check_set_layout = create_set_layout(
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_SHADER_STAGE_COMPUTE_BIT);
   const VkPipelineLayout draw_layout =
      create_layout(draw_set_layout, graphics, sizeof(struct push));
   const VkPipelineLayout check_layout = create_layout(
      check_set_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(struct check));
   const VkDescriptorSet draw_set =
      create_set(descriptor_pool, draw_set_layout);
   write_set(draw_set, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             seen_buffer.buffer, VK_NULL_HANDLE);
   if (t->reads) {
      write_set(draw_set, 1, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
                VK_NULL_HANDLE, images[t->reads].attachment);
   }

   const VkShaderModule vert = MODULE(hs_vert), frag = MODULE(hs_frag);
   const VkShaderModule read = MODULE(hs_read);
   VkPipeline pipelines[NUM_PIPELINES] = {0};
   for (enum pipeline i = 0; i < NUM_PIPELINES; ++i) {
      if ((i == DRAW_READ && !t->reads) ||
          (i == TEST_STENCIL && t->stencil != KEPT))
         continue;
      pipelines[i] =
         create_pipeline(t, i, samples, pass, draw_layout, size, area, vert,
                         i == DRAW_READ ? read : frag);
   }

   /* What to compare: the image, how, and which shader */
   struct {
      const char *what;
      unsigned image;
      struct check check;
      enum { SINGLE, MULTI, STENCIL, NUM_KINDS } kind;
   } checks[MAX_CHECKS];
   unsigned num_checks = 0;
   for (unsigned i = 0; i < colors; ++i) {
      static const char *const names[] = {"color 0", "color 1", "color 2"};
      if (store_op(t->color[i].use) == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
          !resolved)
         continue;
      checks[num_checks].what = names[i];
      checks[num_checks].image = i + (resolved ? colors + 1 : 0);
      checks[num_checks].check = check_color(t, i);
      checks[num_checks].check.scale = scale;
      checks[num_checks++].kind = resolved || samples == 1 ? SINGLE : MULTI;
   }
   const bool depth_stored = t->depth == LOADED || t->depth == CLEARED;
   if (depth_stored || t->part) {
      checks[num_checks].what = "depth";
      checks[num_checks].image = colors;
      checks[num_checks].check = check_depth(t);
      checks[num_checks].check.only_outside = !depth_stored;
      checks[num_checks].check.scale = 1;
      checks[num_checks++].kind = samples == 1 ? SINGLE : MULTI;
   } else if (t->stencil == KEPT) {
      checks[num_checks].what = "stencil";
      checks[num_checks].image = colors;
      checks[num_checks].check = check_kept_stencil();
      checks[num_checks].check.scale = 1;
      checks[num_checks++].kind = STENCIL;
   }

   const VkShaderModule comp[NUM_KINDS] = {
      [SINGLE] = MODULE(hs_check),
      [MULTI] = MODULE(hs_check_multisample),
      [STENCIL] = MODULE(hs_check_stencil),
   };
   VkPipeline check_pipelines[NUM_KINDS];
   for (unsigned i = 0; i < NUM_KINDS; ++i) {
      CHECK(vkCreateComputePipelines(
         dev, VK_NULL_HANDLE, 1,
         &(VkComputePipelineCreateInfo){
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage =
               {
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = comp[i],
                  .pName = "main",
               },
            .layout = check_layout,
         },
         NULL, &check_pipelines[i]));
   }

   VkCommandPool pool;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .queueFamilyIndex = queue_family,
      },
      NULL, &pool));

   VkCommandBuffer cb = begin_command_buffer(pool);
   vkCmdBeginRenderPass(cb,
                        &(VkRenderPassBeginInfo){
                           .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                           .renderPass = fill,
                           .framebuffer = framebuffer,
                           .renderArea = {{0, 0}, {width, height}},
                           .clearValueCount = num_images,
                           .pClearValues = old,
                        },
                        VK_SUBPASS_CONTENTS_INLINE);
   vkCmdEndRenderPass(cb);
   CHECK(vkEndCommandBuffer(cb));
   submit_and_wait(queue, cb, t->name);

   cb = begin_command_buffer(pool);
   vkCmdBeginRenderPass(cb,
                        &(VkRenderPassBeginInfo){
                           .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                           .renderPass = pass,
                           .framebuffer = framebuffer,
                           .renderArea = {{0, 0}, area},
                           .clearValueCount = num_images,
                           .pClearValues = clear,
                        },
                        VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_layout, 0,
                           1, &draw_set, 0, NULL);
   struct recording recording = {
      .cb = cb,
      .layout = draw_layout,
      .pipelines = pipelines,
      .push = {.size = {width, height}, .scale = scale},
   };
   record_draws(&recording, t, layers, triangles);
   vkCmdEndRenderPass(cb);

   for (unsigned i = 0; i < num_checks; ++i) {
      const VkDescriptorSet set =
         create_set(descriptor_pool, check_set_layout);
      write_set(set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_NULL_HANDLE,
                images[checks[i].image].sampled);
      write_set(set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                result_buffer.buffer, VK_NULL_HANDLE);
      struct check *c = &checks[i].check;
      c->size[0] = width;
      c->size[1] = height;
      c->area[0] = area.width;
      c->area[1] = area.height;
      c->samples = checks[i].kind == SINGLE ? 1 : samples;
      c->check = i;
      c->late_layer = t->empty == FIRST_LAYER  ? 0
                      : t->empty == LAST_LAYER ? layers - 1
                                               : UINT32_MAX;
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                        check_pipelines[checks[i].kind]);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, check_layout,
                              0, 1, &set, 0, NULL);
      vkCmdPushConstants(cb, check_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(*c), c);
      vkCmdDispatch(cb, width / 8, height / 8, layers);
   }
   vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                        &(VkMemoryBarrier){
                           .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                           .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
                        },
                        0, NULL, 0, NULL);
   CHECK(vkEndCommandBuffer(cb));
   submit_and_wait(queue, cb, t->name);

   /* The line for this pass */
   const unsigned pieces = 1 + __builtin_popcount(seen->parts);
   bool complete = seen->ran == PARTS + 1, wrong = false;
   for (unsigned i = 0; i < num_checks; ++i) {
      /* A small triangle has 7 pixels on its edge. */
      const struct check *c = &checks[i].check;
      const unsigned pixels =
         c->only_outside ? width * height - area.width * area.height
                         : width * height - 7 * (width / 32) * (height / 64);
      complete &= results[i].checked >= pixels * layers * c->samples;
      for (unsigned w = 0; w < NUM_WHERE; ++w)
         wrong |= results[i].wrong[w] != 0;
   }
   const char *verdict = shim             ? "RECORDED"
                         : !complete      ? "INCOMPLETE"
                         : wrong          ? "WRONG"
                         : many != (pieces > 1) ? (many ? "NOT SPLIT" : "SPLIT")
                                                : "right";
   printf("%-24s %ux %4ux%-4u %s triangles: %-9s", t->name, samples, width,
          height, many ? "many" : "few ", verdict);
   if (pieces > 1)
      printf(" in %u pieces or more", pieces);
   for (unsigned i = 0; !shim && i < num_checks; ++i) {
      const struct result *r = &results[i];
      for (unsigned w = 0; w < NUM_WHERE; ++w) {
         if (r->wrong[w])
            printf("; %s, %s: %u samples", checks[i].what, where_name[w],
                   r->wrong[w]);
      }
      if (r->first != UINT32_MAX) {
         const unsigned pixel = r->first / checks[i].check.samples;
         printf("; the first at (%u, %u) in layer %u has %g %g %g %g",
                pixel % width, pixel / width % height, pixel / (width * height),
                r->got[0], r->got[1], r->got[2], r->got[3]);
      }
   }
   printf("\n");

   CHECK(vkDeviceWaitIdle(dev));
   vkDestroyCommandPool(dev, pool, NULL);
   for (unsigned i = 0; i < NUM_KINDS; ++i) {
      vkDestroyPipeline(dev, check_pipelines[i], NULL);
      vkDestroyShaderModule(dev, comp[i], NULL);
   }
   for (unsigned i = 0; i < NUM_PIPELINES; ++i)
      vkDestroyPipeline(dev, pipelines[i], NULL);
   vkDestroyShaderModule(dev, vert, NULL);
   vkDestroyShaderModule(dev, frag, NULL);
   vkDestroyShaderModule(dev, read, NULL);
   vkDestroyPipelineLayout(dev, draw_layout, NULL);
   vkDestroyPipelineLayout(dev, check_layout, NULL);
   vkDestroyDescriptorPool(dev, descriptor_pool, NULL);
   vkDestroyDescriptorSetLayout(dev, draw_set_layout, NULL);
   vkDestroyDescriptorSetLayout(dev, check_set_layout, NULL);
   destroy_buffer(&seen_buffer);
   destroy_buffer(&result_buffer);
   vkDestroyFramebuffer(dev, framebuffer, NULL);
   vkDestroyRenderPass(dev, fill, NULL);
   vkDestroyRenderPass(dev, pass, NULL);
   for (unsigned i = 0; i < num_images; ++i)
      destroy_image(&images[i]);
   vkDestroyDevice(dev, NULL);
   return shim || !strcmp(verdict, "right");
}

static bool
format_supported(VkFormat format, VkImageAspectFlags aspects,
                 VkSampleCountFlagBits samples)
{
   VkImageFormatProperties p;
   return vkGetPhysicalDeviceImageFormatProperties(
             pdev, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
             image_usage(aspects), 0, &p) == VK_SUCCESS &&
          (p.sampleCounts & samples);
}

static bool
supported(const struct test *t, VkSampleCountFlagBits samples)
{
   bool ok = !t->zs_format ||
             format_supported(t->zs_format, VK_IMAGE_ASPECT_DEPTH_BIT, samples);
   for (unsigned i = 0; i < num_colors(t); ++i) {
      ok &= format_supported(t->color[i].format, VK_IMAGE_ASPECT_COLOR_BIT,
                             samples);
      ok &= has_none || t->color[i].use != KEPT;
   }
   return ok && (has_none || t->stencil != KEPT);
}

static bool
has_extension(const char *name)
{
   uint32_t count = 0;
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, NULL));
   VkExtensionProperties *all = calloc(count, sizeof(*all));
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, all));
   bool found = false;
   for (uint32_t i = 0; i < count; ++i)
      found |= !strcmp(all[i].extensionName, name);
   free(all);
   return found;
}

/* Says whether the kernel takes the flag that this is about. */
static void
print_kernel_feature(void)
{
   VkPhysicalDeviceDrmPropertiesEXT drm = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT,
   };
   if (has_extension(VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME)) {
      vkGetPhysicalDeviceProperties2(
         pdev, &(VkPhysicalDeviceProperties2){
                  .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                  .pNext = &drm,
               });
   }
   char path[64];
   snprintf(path, sizeof(path), "/dev/char/%" PRId64 ":%" PRId64,
            drm.renderMajor, drm.renderMinor);
   const int fd = drm.hasRender ? open(path, O_RDWR | O_CLOEXEC) : -1;
   struct drm_aurora_device_info info = {.size = sizeof(info)};
   const bool known = fd >= 0 && !ioctl(fd, DRM_IOCTL_AURORA_GET_INFO, &info) &&
                      info.gpu_generation;
   printf("kernel has DRM_AURORA_FEAT_SPLIT_EMPTY_TILES: %s\n",
          !known                                                ? "unknown"
          : info.feat_compat & DRM_AURORA_FEAT_SPLIT_EMPTY_TILES ? "yes"
                                                                 : "no");
   if (fd >= 0)
      close(fd);
}

int
main(int argc, char **argv)
{
   unsigned triangles = 48000000;
   int first_name = 1;
   for (; first_name < argc && argv[first_name][0] == '-'; ++first_name) {
      if (!strcmp(argv[first_name], "--shim")) {
         shim = true;
      } else if (!strcmp(argv[first_name], "--driver-split")) {
         driver_split = true;
      } else if (!strcmp(argv[first_name], "--triangles") &&
                 first_name + 1 < argc) {
         triangles = strtoul(argv[++first_name], NULL, 0);
      } else {
         fprintf(stderr,
                 "usage: %s [--shim] [--driver-split] [--triangles N] "
                 "[PASS...]\n",
                 argv[0]);
         return 1;
      }
   }
   if (triangles <= FEW_TRIANGLES) {
      fprintf(stderr, "too few triangles\n");
      return 1;
   }
   /* Keep what was printed if the driver crashes. */
   setvbuf(stdout, NULL, _IOLBF, 0);

   VkInstance instance;
   CHECK(vkCreateInstance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo =
            &(VkApplicationInfo){
               .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
               .apiVersion = VK_API_VERSION_1_2,
            },
      },
      NULL, &instance));
   uint32_t count = 1;
   if (vkEnumeratePhysicalDevices(instance, &count, &pdev) < 0 || !count)
      return 77;

   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &vk12,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &features);
   if (!vk12.shaderOutputLayer || !features.features.independentBlend ||
       !features.features.sampleRateShading ||
       !features.features.vertexPipelineStoresAndAtomics ||
       !features.features.fragmentStoresAndAtomics) {
      printf("a feature is missing\n");
      return 77;
   }
   has_none = has_extension(VK_EXT_LOAD_STORE_OP_NONE_EXTENSION_NAME);
   if (driver_split) {
      VkPhysicalDeviceDepthBiasControlFeaturesEXT bias = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT,
      };
      if (has_extension(VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME)) {
         vkGetPhysicalDeviceFeatures2(
            pdev, &(VkPhysicalDeviceFeatures2){
                     .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                     .pNext = &bias,
                  });
      }
      if (!bias.depthBiasControl || !bias.floatRepresentation) {
         printf("the kind of depth bias can't change\n");
         return 77;
      }
   }

   VkQueueFamilyProperties families[8];
   count = ARRAY_SIZE(families);
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &count, families);
   while (queue_family < count &&
          !(families[queue_family].queueFlags & VK_QUEUE_GRAPHICS_BIT))
      ++queue_family;
   if (queue_family == count)
      return 77;

   VkPhysicalDeviceDriverProperties driver = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
   };
   VkPhysicalDeviceProperties2 properties = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &driver,
   };
   vkGetPhysicalDeviceProperties2(pdev, &properties);
   printf("%s, %s\n", properties.properties.deviceName, driver.driverInfo);
   print_kernel_feature();
   if (driver_split)
      printf("the driver splits every pass before its late draws\n");

   unsigned ran = 0, failed = 0, skipped = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      const struct test *t = &tests[i];
      bool wanted = first_name == argc;
      for (int a = first_name; a < argc; ++a)
         wanted |= !strcmp(argv[a], t->name);
      for (unsigned samples = 1; wanted && samples <= 4; samples *= 2) {
         if (!(t->samples & samples))
            continue;
         if (!supported(t, samples)) {
            printf("%-24s %ux skipped, not supported\n", t->name, samples);
            ++skipped;
            continue;
         }
         for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
            /* The recording doesn't depend on the size, and four large layers
             * need much memory. */
            if ((shim && s != 1) || (t->empty && s == 2))
               continue;
            for (unsigned many = shim && !driver_split; many <= !driver_split;
                 ++many) {
               failed += !run(t, samples, sizes[s].width, sizes[s].height,
                              many ? triangles : FEW_TRIANGLES);
               ++ran;
            }
         }
      }
   }
   vkDestroyInstance(instance, NULL);
   printf("%u of %u passes failed, %u skipped\n", failed, ran, skipped);
   return failed ? 1 : ran ? 0 : 77;
}
