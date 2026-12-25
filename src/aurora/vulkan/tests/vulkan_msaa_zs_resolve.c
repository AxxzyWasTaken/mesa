/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Resolves of depth and stencil at the end of a multisampled pass (mesa#4130):
 * whether they are right, and what they cost.
 *
 *   vulkan-msaa-zs-resolve [size=256] [triangles=600]
 *
 * draws passes of an RGBA8 and a D32S8 attachment with every combination of
 *   - 2 and 4 samples, 1 and 2 layers (multiview),
 *   - vkCmdBeginRendering and VkRenderPass,
 *   - colour resolved (average) or not,
 *   - depth and stencil resolved with sample zero, min, max or not at all,
 *   - samples stored or dropped,
 *   - a render area that covers all images, a part of them, or all but a
 *     larger depth/stencil resolve image,
 *   - depth and stencil cleared and drawn in the pass, or loaded from an
 *     earlier pass and only tested, or loaded and not even tested.
 * A compute shader compares every resolved pixel, and every stored sample, with
 * the samples of a pass that stores all of them and resolves nothing. Outside
 * of the render area, and where nothing is resolved, the resolve images must
 * keep what they had.
 *
 *   vulkan-msaa-zs-resolve bench=1x|none|color|depth|stencil|both|all
 *                          [size=4096] [triangles=4000] [frames=1200]
 *                          [samples=4] [format=d32|d32s8] [mode=zero|min|max]
 *                          [api=dynamic|renderpass] [loaded=0|1] [larger=0|1]
 *                          [store=0|1]
 *
 * draws one such pass per frame and prints its GPU time. `both` resolves colour
 * and depth, `all` also stencil. With loaded=1 the pass only tests the depth of
 * a pass before the first frame. For the memory traffic run every case as
 *
 *   perf stat -a -e apple_mcc/read_bytes/,apple_mcc/write_bytes/ \
 *      vulkan-msaa-zs-resolve bench=both
 *
 * and divide by the frames.
 *
 * Exit 0 = PASS, 1 = FAIL, 77 = SKIP (not supported). */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "vulkan_msaa_zs_resolve_shaders.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      VkResult r_ = (x);                                                       \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #x, r_);                                  \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))

#define COLOR VK_IMAGE_ASPECT_COLOR_BIT
#define Z     VK_IMAGE_ASPECT_DEPTH_BIT
#define S     VK_IMAGE_ASPECT_STENCIL_BIT

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;
static VkPhysicalDeviceMemoryProperties memory;

struct image {
   VkImage image;
   VkDeviceMemory mem;
   VkImageView att, sampled[2]; /* colour, or depth and stencil */
   VkImageAspectFlags aspects;
   VkImageLayout layout;
   uint32_t layers;
};

static uint32_t
memory_type(uint32_t bits, VkMemoryPropertyFlags flags)
{
   for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
      if ((bits >> i & 1) &&
          (memory.memoryTypes[i].propertyFlags & flags) == flags)
         return i;
   }
   fprintf(stderr, "no memory type\n");
   exit(1);
}

static VkImageView
create_view(const struct image *img, VkFormat format,
            VkImageAspectFlags aspects, bool array)
{
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img->image,
      .viewType = array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspects, 0, 1, 0, img->layers},
   };
   VkImageView view;
   CHECK(vkCreateImageView(dev, &info, NULL, &view));
   return view;
}

static struct image
create_image(VkFormat format, uint32_t samples, uint32_t size, uint32_t layers,
             VkImageUsageFlags usage)
{
   struct image img = {
      .aspects = format == VK_FORMAT_R8G8B8A8_UNORM ? COLOR
                 : format == VK_FORMAT_D32_SFLOAT   ? Z
                                                    : Z | S,
      .layout = VK_IMAGE_LAYOUT_UNDEFINED,
      .layers = layers,
   };
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {size, size, 1},
      .mipLevels = 1,
      .arrayLayers = layers,
      .samples = (VkSampleCountFlagBits)samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage | (img.aspects == COLOR
                           ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                           : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT),
   };
   CHECK(vkCreateImage(dev, &info, NULL, &img.image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, img.image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex =
         memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   CHECK(vkAllocateMemory(dev, &alloc, NULL, &img.mem));
   CHECK(vkBindImageMemory(dev, img.image, img.mem, 0));
   img.att = create_view(&img, format, img.aspects, layers > 1);
   if (usage & VK_IMAGE_USAGE_SAMPLED_BIT) {
      img.sampled[0] = create_view(&img, format, img.aspects & ~S, true);
      if (img.aspects & S)
         img.sampled[1] = create_view(&img, format, S, true);
   }
   return img;
}

static void
destroy_image(struct image *img)
{
   vkDestroyImageView(dev, img->att, NULL);
   vkDestroyImageView(dev, img->sampled[0], NULL);
   vkDestroyImageView(dev, img->sampled[1], NULL);
   vkDestroyImage(dev, img->image, NULL);
   vkFreeMemory(dev, img->mem, NULL);
}

/* Wait for everything before and change the layout. */
static void
transition(VkCommandBuffer cb, struct image *img, VkImageLayout layout,
           bool discard)
{
   const VkImageMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
      .oldLayout = discard ? VK_IMAGE_LAYOUT_UNDEFINED : img->layout,
      .newLayout = layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img->image,
      .subresourceRange = {img->aspects, 0, 1, 0, img->layers},
   };
   vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL,
                        1, &barrier);
   img->layout = layout;
}

static void
attach(VkCommandBuffer cb, struct image *img, bool discard)
{
   transition(cb, img,
              img->aspects == COLOR
                 ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                 : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
              discard);
}

/* What the draws of a pass do with depth and stencil. */
enum use { WRITE, TEST, IGNORE, USE_COUNT };

struct pipelines {
   VkRenderPass pass; /* Any with one subpass and these formats will do. */
   VkPipeline dynamic[USE_COUNT], legacy[USE_COUNT];
};

struct pass {
   struct image *color, *zs, *one_color,
      *one_zs; /* The last two may be NULL. */
   VkFormat zs_format;
   uint32_t samples, triangles;
   VkRect2D area;
   VkResolveModeFlagBits color_mode, z_mode, s_mode;
   enum use use; /* WRITE clears depth and stencil, the others load them. */
   bool store_color, store_zs, legacy;
};

static VkPipelineLayout draw_layout;
static float scale;

/* Objects of the legacy passes in a command buffer. */
static struct {
   VkRenderPass pass;
   VkFramebuffer fb;
} garbage[8];
static unsigned garbage_count;

static void
collect_garbage(void)
{
   while (garbage_count) {
      garbage_count--;
      vkDestroyFramebuffer(dev, garbage[garbage_count].fb, NULL);
      vkDestroyRenderPass(dev, garbage[garbage_count].pass, NULL);
   }
}

static VkRenderPass
create_render_pass(const struct pass *p, uint32_t layers, VkImageView *views,
                   uint32_t *view_count)
{
   const VkAttachmentLoadOp zs_load = p->use == WRITE
                                         ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                         : VK_ATTACHMENT_LOAD_OP_LOAD;
   const VkAttachmentStoreOp color_store =
      p->store_color ? VK_ATTACHMENT_STORE_OP_STORE
                     : VK_ATTACHMENT_STORE_OP_DONT_CARE;
   const VkAttachmentStoreOp zs_store = p->store_zs
                                           ? VK_ATTACHMENT_STORE_OP_STORE
                                           : VK_ATTACHMENT_STORE_OP_DONT_CARE;
   const struct image *images[4] = {p->color, p->zs, p->one_color, p->one_zs};
   VkAttachmentDescription2 desc[4];
   VkAttachmentReference2 ref[4];
   uint32_t count = 0;
   for (unsigned i = 0; i < 4; ++i) {
      ref[i] = (VkAttachmentReference2){
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
         .attachment = VK_ATTACHMENT_UNUSED,
      };
      const bool zs = i & 1, one = i >= 2;
      if ((i == 2 && !p->color_mode) || (i == 3 && !p->z_mode && !p->s_mode))
         continue;
      const VkImageLayout layout =
         zs ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      desc[count] = (VkAttachmentDescription2){
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = zs ? p->zs_format : VK_FORMAT_R8G8B8A8_UNORM,
         .samples =
            one ? VK_SAMPLE_COUNT_1_BIT : (VkSampleCountFlagBits)p->samples,
         /* An aspect that isn't resolved has to keep its contents. */
         .loadOp = one  ? VK_ATTACHMENT_LOAD_OP_LOAD
                   : zs ? zs_load
                        : VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = one  ? VK_ATTACHMENT_STORE_OP_STORE
                    : zs ? zs_store
                         : color_store,
         .stencilLoadOp = one ? VK_ATTACHMENT_LOAD_OP_LOAD : zs_load,
         .stencilStoreOp = one ? VK_ATTACHMENT_STORE_OP_STORE : zs_store,
         .initialLayout = layout,
         .finalLayout = layout,
      };
      ref[i].attachment = count;
      ref[i].layout = layout;
      if (views)
         views[count] = images[i]->att;
      count++;
   }
   const VkSubpassDescriptionDepthStencilResolve zs_resolve = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE,
      .depthResolveMode = p->z_mode,
      .stencilResolveMode = p->s_mode,
      .pDepthStencilResolveAttachment = &ref[3],
   };
   const VkSubpassDescription2 subpass = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
      .pNext = p->z_mode || p->s_mode ? &zs_resolve : NULL,
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .viewMask = layers > 1 ? (1u << layers) - 1 : 0,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ref[0],
      .pResolveAttachments = &ref[2],
      .pDepthStencilAttachment = &ref[1],
   };
   const VkRenderPassCreateInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
      .attachmentCount = count,
      .pAttachments = desc,
      .subpassCount = 1,
      .pSubpasses = &subpass,
   };
   VkRenderPass pass;
   CHECK(vkCreateRenderPass2(dev, &info, NULL, &pass));
   if (view_count)
      *view_count = count;
   return pass;
}

static const VkClearValue clear_color = {
   .color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
};
static const VkClearValue clear_zs = {.depthStencil = {1.0f, 7}};

static void
begin_legacy(VkCommandBuffer cb, const struct pass *p)
{
   VkImageView views[4];
   uint32_t count;
   VkRenderPass pass = create_render_pass(p, p->color->layers, views, &count);
   const VkFramebufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = pass,
      .attachmentCount = count,
      .pAttachments = views,
      .width = p->area.offset.x + p->area.extent.width,
      .height = p->area.offset.y + p->area.extent.height,
      .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(vkCreateFramebuffer(dev, &info, NULL, &fb));
   if (garbage_count == ARRAY_SIZE(garbage)) {
      fprintf(stderr, "too many render passes\n");
      exit(1);
   }
   garbage[garbage_count].pass = pass;
   garbage[garbage_count++].fb = fb;

   const VkClearValue clear[2] = {clear_color, clear_zs};
   const VkRenderPassBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = pass,
      .framebuffer = fb,
      .renderArea = p->area,
      .clearValueCount = 2,
      .pClearValues = clear,
   };
   vkCmdBeginRenderPass(cb, &begin, VK_SUBPASS_CONTENTS_INLINE);
}

static VkRenderingAttachmentInfo
rendering_attachment(const struct image *img, const struct image *one,
                     VkResolveModeFlagBits mode, bool load, bool store,
                     VkClearValue clear)
{
   return (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = img->att,
      .imageLayout = img->layout,
      .resolveMode = mode,
      .resolveImageView = mode ? one->att : VK_NULL_HANDLE,
      .resolveImageLayout = mode ? one->layout : VK_IMAGE_LAYOUT_UNDEFINED,
      .loadOp = load ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = store ? VK_ATTACHMENT_STORE_OP_STORE
                       : VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .clearValue = clear,
   };
}

static void
begin_dynamic(VkCommandBuffer cb, const struct pass *p)
{
   const bool load = p->use != WRITE;
   const VkRenderingAttachmentInfo color =
      rendering_attachment(p->color, p->one_color, p->color_mode, false,
                           p->store_color, clear_color);
   const VkRenderingAttachmentInfo z = rendering_attachment(
      p->zs, p->one_zs, p->z_mode, load, p->store_zs, clear_zs);
   const VkRenderingAttachmentInfo s = rendering_attachment(
      p->zs, p->one_zs, p->s_mode, load, p->store_zs, clear_zs);
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = p->area,
      .layerCount = 1,
      .viewMask = p->color->layers > 1 ? (1u << p->color->layers) - 1 : 0,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
      .pDepthAttachment = &z,
      .pStencilAttachment = p->zs->aspects & S ? &s : NULL,
   };
   vkCmdBeginRendering(cb, &info);
}

/* All images are attachments by now. */
static void
record_pass(VkCommandBuffer cb, const struct pipelines *pipes,
            const struct pass *p, uint32_t size)
{
   if (p->legacy)
      begin_legacy(cb, p);
   else
      begin_dynamic(cb, p);
   vkCmdBindPipeline(
      cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
      p->legacy ? pipes->legacy[p->use] : pipes->dynamic[p->use]);
   const VkViewport viewport = {0, 0, size, size, 0, 1};
   vkCmdSetViewport(cb, 0, 1, &viewport);
   vkCmdSetScissor(cb, 0, 1, &p->area);
   vkCmdPushConstants(cb, draw_layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                      sizeof(scale), &scale);
   vkCmdDraw(cb, 3 * p->triangles, 1, 0, 0);
   if (p->legacy)
      vkCmdEndRenderPass(cb);
   else
      vkCmdEndRendering(cb);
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
   CHECK(vkCreateShaderModule(dev, &info, NULL, &module));
   return module;
}

static VkPipeline
create_pipeline(VkShaderModule vs, VkShaderModule fs, uint32_t samples,
                uint32_t layers, VkFormat zs_format, enum use use,
                VkRenderPass pass)
{
   const VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;
   const bool has_stencil = zs_format != VK_FORMAT_D32_SFLOAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .viewMask = layers > 1 ? (1u << layers) - 1 : 0,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_format,
      .depthAttachmentFormat = zs_format,
      .stencilAttachmentFormat = has_stencil ? zs_format : VK_FORMAT_UNDEFINED,
   };
   const VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT,
       .module = vs,
       .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = fs,
       .pName = "main"},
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
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = (VkSampleCountFlagBits)samples,
   };
   /* WRITE counts the fragments in stencil. TEST passes where one was drawn. */
   const VkStencilOp op =
      use == WRITE ? VK_STENCIL_OP_INCREMENT_AND_WRAP : VK_STENCIL_OP_KEEP;
   const VkStencilOpState stencil = {
      .failOp = op,
      .passOp = op,
      .depthFailOp = op,
      .compareOp =
         use == WRITE ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_NOT_EQUAL,
      .compareMask = 0xff,
      .writeMask = 0xff,
      .reference = clear_zs.depthStencil.stencil,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = use != IGNORE,
      .depthWriteEnable = use == WRITE,
      .depthCompareOp = use == WRITE ? VK_COMPARE_OP_LESS : VK_COMPARE_OP_EQUAL,
      .stencilTestEnable = has_stencil && use != IGNORE,
      .front = stencil,
      .back = stencil,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkDynamicState dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                     VK_DYNAMIC_STATE_SCISSOR};
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(dynamic),
      .pDynamicStates = dynamic,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = pass ? NULL : &rendering,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
      .layout = draw_layout,
      .renderPass = pass,
   };
   VkPipeline pipeline;
   CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                   &pipeline));
   return pipeline;
}

static struct pipelines
create_pipelines(uint32_t samples, uint32_t layers, VkFormat zs_format)
{
   const struct pass any = {.zs_format = zs_format, .samples = samples};
   struct pipelines p = {
      .pass = create_render_pass(&any, layers, NULL, NULL),
   };
   VkShaderModule vs =
      create_module(msaa_zs_resolve_vert, sizeof(msaa_zs_resolve_vert));
   VkShaderModule fs =
      create_module(msaa_zs_resolve_frag, sizeof(msaa_zs_resolve_frag));
   for (unsigned use = 0; use < USE_COUNT; ++use) {
      p.dynamic[use] = create_pipeline(vs, fs, samples, layers, zs_format,
                                       (enum use)use, VK_NULL_HANDLE);
      p.legacy[use] = create_pipeline(vs, fs, samples, layers, zs_format,
                                      (enum use)use, p.pass);
   }
   vkDestroyShaderModule(dev, vs, NULL);
   vkDestroyShaderModule(dev, fs, NULL);
   return p;
}

static void
destroy_pipelines(struct pipelines *p)
{
   for (unsigned use = 0; use < USE_COUNT; ++use) {
      vkDestroyPipeline(dev, p->dynamic[use], NULL);
      vkDestroyPipeline(dev, p->legacy[use], NULL);
   }
   vkDestroyRenderPass(dev, p->pass, NULL);
}

static VkCommandBuffer
begin_commands(VkCommandBufferUsageFlags usage)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(vkAllocateCommandBuffers(dev, &alloc, &cb));
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = usage,
   };
   CHECK(vkBeginCommandBuffer(cb, &begin));
   return cb;
}

static void
submit(VkCommandBuffer cb, VkFence fence)
{
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   };
   CHECK(vkQueueSubmit(queue, 1, &info, fence));
}

static void
finish(VkCommandBuffer cb)
{
   CHECK(vkEndCommandBuffer(cb));
   submit(cb, VK_NULL_HANDLE);
   CHECK(vkQueueWaitIdle(queue));
   vkFreeCommandBuffers(dev, pool, 1, &cb);
   collect_garbage();
}

/* Clear a resolve image to what the compute shader calls OLD_*. */
static void
clear_old(VkCommandBuffer cb, struct image *img)
{
   transition(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true);
   const VkImageSubresourceRange range = {img->aspects, 0, 1, 0, img->layers};
   if (img->aspects == COLOR) {
      const VkClearColorValue old = {.float32 = {1, 0, 1, 1}};
      vkCmdClearColorImage(cb, img->image, img->layout, &old, 1, &range);
   } else {
      const VkClearDepthStencilValue old = {0.0625f, 0x55};
      vkCmdClearDepthStencilImage(cb, img->image, img->layout, &old, 1, &range);
   }
}

/* The compute shader's buffer and push constants. */
struct result {
   uint32_t wrong[6], mixed[3], first[6];
};
struct check {
   int32_t area[4], samples, color_mode, z_mode, s_mode, stored;
};

static struct {
   VkDescriptorSetLayout set_layout;
   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkDescriptorPool pool;
   VkDescriptorSet set;
   VkBuffer buffer;
   VkDeviceMemory mem;
   struct result *map;
} checker;

static void
create_checker(void)
{
   VkDescriptorSetLayoutBinding bindings[10];
   for (uint32_t i = 0; i < 10; ++i) {
      bindings[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = i < 9 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                                 : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
   }
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 10,
      .pBindings = bindings,
   };
   CHECK(
      vkCreateDescriptorSetLayout(dev, &set_info, NULL, &checker.set_layout));
   const VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                     sizeof(struct check)};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &checker.set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   CHECK(vkCreatePipelineLayout(dev, &layout_info, NULL, &checker.layout));
   VkShaderModule cs =
      create_module(msaa_zs_resolve_comp, sizeof(msaa_zs_resolve_comp));
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = cs,
                .pName = "main"},
      .layout = checker.layout,
   };
   CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                  &checker.pipeline));
   vkDestroyShaderModule(dev, cs, NULL);
   const VkDescriptorPoolSize sizes[] = {
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 9},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 2,
      .pPoolSizes = sizes,
   };
   CHECK(vkCreateDescriptorPool(dev, &pool_info, NULL, &checker.pool));
   const VkDescriptorSetAllocateInfo set_alloc = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = checker.pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &checker.set_layout,
   };
   CHECK(vkAllocateDescriptorSets(dev, &set_alloc, &checker.set));

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = sizeof(struct result),
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   CHECK(vkCreateBuffer(dev, &buffer_info, NULL, &checker.buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, checker.buffer, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = memory_type(req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   };
   CHECK(vkAllocateMemory(dev, &alloc, NULL, &checker.mem));
   CHECK(vkBindBufferMemory(dev, checker.buffer, checker.mem, 0));
   CHECK(vkMapMemory(dev, checker.mem, 0, VK_WHOLE_SIZE, 0,
                     (void **)&checker.map));
}

static void
destroy_checker(void)
{
   vkDestroyBuffer(dev, checker.buffer, NULL);
   vkFreeMemory(dev, checker.mem, NULL);
   vkDestroyDescriptorPool(dev, checker.pool, NULL);
   vkDestroyPipeline(dev, checker.pipeline, NULL);
   vkDestroyPipelineLayout(dev, checker.layout, NULL);
   vkDestroyDescriptorSetLayout(dev, checker.set_layout, NULL);
}

/* Compare the images of pass p with the reference samples. */
static void
record_check(VkCommandBuffer cb, const struct pass *p, struct image *ref_color,
             struct image *ref_zs, uint32_t size)
{
   const bool stored = p->store_color && p->store_zs;
   struct image *images[6] = {
      ref_color,
      ref_zs,
      stored ? p->color : ref_color,
      stored ? p->zs : ref_zs,
      p->one_color,
      p->one_zs,
   };
   VkDescriptorImageInfo info[9];
   VkWriteDescriptorSet writes[10];
   for (uint32_t i = 0; i < 9; ++i) {
      struct image *img = images[i / 3 * 2 + (i % 3 != 0)];
      if (img->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
         transition(cb, img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
      info[i] = (VkDescriptorImageInfo){
         .imageView = img->sampled[i % 3 == 2],
         .imageLayout = img->layout,
      };
      writes[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = checker.set,
         .dstBinding = i,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &info[i],
      };
   }
   const VkDescriptorBufferInfo buffer = {checker.buffer, 0, VK_WHOLE_SIZE};
   writes[9] = (VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = checker.set,
      .dstBinding = 9,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &buffer,
   };
   vkUpdateDescriptorSets(dev, 10, writes, 0, NULL);

   const struct check push = {
      .area = {p->area.offset.x, p->area.offset.y,
               p->area.offset.x + p->area.extent.width,
               p->area.offset.y + p->area.extent.height},
      .samples = p->samples,
      .color_mode = p->color_mode,
      .z_mode = p->z_mode,
      .s_mode = p->s_mode,
      .stored = stored,
   };
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, checker.pipeline);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, checker.layout,
                           0, 1, &checker.set, 0, NULL);
   vkCmdPushConstants(cb, checker.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      sizeof(push), &push);
   vkCmdDispatch(cb, (size + 7) / 8, (size + 7) / 8, p->color->layers);
   const VkMemoryBarrier host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, NULL, 0,
                        NULL);
}

/* The passes of a frame: one that draws depth and stencil if p only loads them,
 * then p. */
static void
record_frame(VkCommandBuffer cb, const struct pipelines *pipes,
             const struct pass *p, uint32_t size)
{
   attach(cb, p->color, true);
   attach(cb, p->zs, true);
   if (p->use != WRITE) {
      struct pass first = *p;
      first.use = WRITE;
      first.color_mode = first.z_mode = first.s_mode = VK_RESOLVE_MODE_NONE;
      first.store_color = false;
      first.store_zs = true;
      record_pass(cb, pipes, &first, size);
      attach(cb, p->color, true);
      attach(cb, p->zs, false);
   }
   record_pass(cb, pipes, p, size);
}

static const char *
mode_name(VkResolveModeFlagBits mode)
{
   return mode == VK_RESOLVE_MODE_NONE              ? "none"
          : mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT ? "zero"
          : mode == VK_RESOLVE_MODE_MIN_BIT         ? "min"
          : mode == VK_RESOLVE_MODE_MAX_BIT         ? "max"
                                                    : "average";
}

static int
check_values(uint32_t size, uint32_t triangles,
             const VkPhysicalDeviceVulkan12Properties *props,
             VkSampleCountFlags counts)
{
   static const VkResolveModeFlagBits modes[] = {
      VK_RESOLVE_MODE_NONE, VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      VK_RESOLVE_MODE_MIN_BIT, VK_RESOLVE_MODE_MAX_BIT};
   static const char *area_names[] = {"whole", "part", "larger"};
   static const char *use_names[] = {"drawn", "tested", "loaded"};
   static const char *what[] = {"resolved colour",  "resolved depth",
                                "resolved stencil", "stored colour",
                                "stored depth",     "stored stencil"};
   const VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;
   const VkFormat zs_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   const VkImageUsageFlags sampled = VK_IMAGE_USAGE_SAMPLED_BIT;
   const VkImageUsageFlags dst = sampled | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   unsigned passes = 0, wrong = 0, skipped = 0;

   create_checker();
   for (uint32_t samples = 2; samples <= 4; samples *= 2) {
      if (!(counts & samples)) {
         printf("skip %u samples\n", samples);
         continue;
      }
      for (uint32_t layers = 1; layers <= 2; ++layers) {
         struct pipelines pipes = create_pipelines(samples, layers, zs_format);
         struct image ref[2] = {
            create_image(color_format, samples, size, layers, sampled),
            create_image(zs_format, samples, size, layers, sampled),
         };
         /* Dropped samples can't be sampled: these images may be compressed or
          * stay in the tile where the stored ones can't. */
         struct image ms[2][2] = {
            {create_image(color_format, samples, size, layers, 0),
             create_image(zs_format, samples, size, layers, 0)},
            {create_image(color_format, samples, size, layers, sampled),
             create_image(zs_format, samples, size, layers, sampled)},
         };
         struct image one_color =
            create_image(color_format, 1, size, layers, dst);
         struct image one_zs[2] = {
            create_image(zs_format, 1, size, layers, dst),
            create_image(zs_format, 1, 2 * size, layers, dst),
         };

         for (unsigned area = 0; area < 3; ++area) {
            for (unsigned use = 0; use < USE_COUNT; ++use) {
               struct pass p = {
                  .color = &ref[0],
                  .zs = &ref[1],
                  .zs_format = zs_format,
                  .samples = samples,
                  .triangles = triangles,
                  .area = area == 1 ? (VkRect2D){{size / 8 + 5, size / 4 + 3},
                                                 {size / 2 + 9, size / 3 + 7}}
                                    : (VkRect2D){{0, 0}, {size, size}},
                  .use = (enum use)use,
                  .store_color = true,
                  .store_zs = true,
               };
               VkCommandBuffer cb =
                  begin_commands(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
               record_frame(cb, &pipes, &p, size);
               finish(cb);

               for (unsigned n = 0; n < 2 * 2 * 2 * 4 * 4; ++n) {
                  const bool store = n >> 1 & 1;
                  p.legacy = n & 1;
                  p.store_color = p.store_zs = store;
                  p.color_mode = n >> 2 & 1 ? VK_RESOLVE_MODE_AVERAGE_BIT
                                            : VK_RESOLVE_MODE_NONE;
                  p.z_mode = modes[n >> 3 & 3];
                  p.s_mode = modes[n >> 5 & 3];
                  p.color = &ms[store][0];
                  p.zs = &ms[store][1];
                  p.one_color = &one_color;
                  p.one_zs = &one_zs[area == 2];
                  if (!p.color_mode && !p.z_mode && !p.s_mode)
                     continue;
                  if ((p.z_mode & ~props->supportedDepthResolveModes) ||
                      (p.s_mode & ~props->supportedStencilResolveModes) ||
                      (p.z_mode != p.s_mode && !props->independentResolve &&
                       !((!p.z_mode || !p.s_mode) &&
                         props->independentResolveNone))) {
                     skipped++;
                     continue;
                  }

                  memset(checker.map, 0, sizeof(*checker.map));
                  cb = begin_commands(
                     VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
                  clear_old(cb, p.one_color);
                  clear_old(cb, p.one_zs);
                  attach(cb, p.one_color, false);
                  attach(cb, p.one_zs, false);
                  record_frame(cb, &pipes, &p, size);
                  record_check(cb, &p, &ref[0], &ref[1],
                               area == 2 ? 2 * size : size);
                  finish(cb);
                  passes++;

                  const struct result r = *checker.map;
                  bool ok = r.mixed[0] && r.mixed[1] && r.mixed[2];
                  if (!ok) {
                     printf("no pixels with different samples: colour %u, "
                            "depth %u, stencil %u\n",
                            r.mixed[0], r.mixed[1], r.mixed[2]);
                  }
                  for (unsigned i = 0; i < ARRAY_SIZE(what); ++i) {
                     if (!r.wrong[i])
                        continue;
                     ok = false;
                     printf("WRONG %s: %u pixels, one at %u,%u\n", what[i],
                            r.wrong[i], r.first[i] & 0xffff, r.first[i] >> 16);
                  }
                  if (!ok) {
                     wrong++;
                     printf("   in: %u samples, %u layers, %s, colour %s, "
                            "depth %s, stencil %s, samples %s, area %s, depth "
                            "and stencil %s\n",
                            samples, layers,
                            p.legacy ? "VkRenderPass" : "dynamic rendering",
                            mode_name(p.color_mode), mode_name(p.z_mode),
                            mode_name(p.s_mode), store ? "stored" : "dropped",
                            area_names[area], use_names[use]);
                     fflush(stdout);
                  }
               }
            }
         }

         destroy_image(&ref[0]);
         destroy_image(&ref[1]);
         for (unsigned i = 0; i < 4; ++i)
            destroy_image(&ms[i / 2][i % 2]);
         destroy_image(&one_color);
         destroy_image(&one_zs[0]);
         destroy_image(&one_zs[1]);
         destroy_pipelines(&pipes);
      }
   }
   destroy_checker();
   printf("%u passes, %u wrong, %u with resolve modes that aren't supported\n",
          passes, wrong, skipped);
   printf("%s\n", wrong ? "FAIL" : passes ? "PASS" : "SKIP");
   return wrong ? 1 : passes ? 0 : 77;
}

static int
compare_double(const void *a, const void *b)
{
   const double x = *(const double *)a, y = *(const double *)b;
   return (x > y) - (x < y);
}

static double
now_ms(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* Draw p once per frame, with up to three frames in flight. */
static int
bench(const struct pipelines *pipes, struct pass *p, uint32_t size,
      uint32_t frames, float period, const char *name)
{
   enum { RING = 3 };
   const VkQueryPoolCreateInfo query_info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 2 * RING,
   };
   VkQueryPool queries;
   CHECK(vkCreateQueryPool(dev, &query_info, NULL, &queries));

   VkCommandBuffer cb =
      begin_commands(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
   attach(cb, p->color, true);
   attach(cb, p->zs, true);
   if (p->one_color)
      attach(cb, p->one_color, true);
   if (p->one_zs)
      attach(cb, p->one_zs, true);
   if (p->use != WRITE) {
      struct pass first = *p;
      first.use = WRITE;
      first.color_mode = first.z_mode = first.s_mode = VK_RESOLVE_MODE_NONE;
      first.store_color = false;
      first.store_zs = true;
      record_pass(cb, pipes, &first, size);
   }
   finish(cb);

   VkCommandBuffer cbs[RING];
   VkFence fences[RING];
   for (unsigned i = 0; i < RING; ++i) {
      const VkFenceCreateInfo fence = {
         .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
      };
      CHECK(vkCreateFence(dev, &fence, NULL, &fences[i]));
      cbs[i] = begin_commands(0);
      vkCmdResetQueryPool(cbs[i], queries, 2 * i, 2);
      const VkMemoryBarrier barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
         .dstAccessMask =
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
      };
      vkCmdPipelineBarrier(cbs[i], VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier,
                           0, NULL, 0, NULL);
      vkCmdWriteTimestamp(cbs[i], VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries,
                          2 * i);
      record_pass(cbs[i], pipes, p, size);
      vkCmdWriteTimestamp(cbs[i], VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries,
                          2 * i + 1);
      CHECK(vkEndCommandBuffer(cbs[i]));
   }

   double *gpu = calloc(frames, sizeof(*gpu)), sum = 0;
   if (!gpu)
      return 1;
   const double start = now_ms();
   for (uint32_t f = 0; f < frames + RING; ++f) {
      const unsigned i = f % RING;
      if (f >= RING && f - RING < frames) {
         CHECK(vkWaitForFences(dev, 1, &fences[i], VK_TRUE, UINT64_MAX));
         CHECK(vkResetFences(dev, 1, &fences[i]));
         uint64_t t[2];
         CHECK(vkGetQueryPoolResults(
            dev, queries, 2 * i, 2, sizeof(t), t, sizeof(t[0]),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
         gpu[f - RING] = (double)(t[1] - t[0]) * period / 1e6;
         sum += gpu[f - RING];
      }
      if (f < frames)
         submit(cbs[i], fences[i]);
   }
   CHECK(vkQueueWaitIdle(queue));
   const double wall = now_ms() - start;
   qsort(gpu, frames, sizeof(*gpu), compare_double);
   printf(
      "%-8s %ux%u %ux, %u triangles, %u frames, colour %s, depth %s, "
      "stencil %s: GPU median %.3f ms, mean %.3f ms, wall %.3f ms a frame\n",
      name, size, size, p->samples, p->triangles, frames,
      mode_name(p->color_mode), mode_name(p->z_mode), mode_name(p->s_mode),
      gpu[frames / 2], sum / frames, wall / frames);
   free(gpu);
   for (unsigned i = 0; i < RING; ++i)
      vkDestroyFence(dev, fences[i], NULL);
   vkFreeCommandBuffers(dev, pool, RING, cbs);
   vkDestroyQueryPool(dev, queries, NULL);
   collect_garbage();
   return 0;
}

static const char *
option(int argc, char **argv, const char *name, const char *otherwise)
{
   const size_t length = strlen(name);
   for (int i = 1; i < argc; ++i) {
      if (!strncmp(argv[i], name, length) && argv[i][length] == '=')
         return argv[i] + length + 1;
   }
   return otherwise;
}

static uint32_t
number(int argc, char **argv, const char *name, uint32_t otherwise)
{
   const char *value = option(argc, argv, name, NULL);
   return value ? strtoul(value, NULL, 0) : otherwise;
}

int
main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   const char *name = option(argc, argv, "bench", NULL);
   const uint32_t size = number(argc, argv, "size", name ? 4096 : 256);
   const uint32_t triangles =
      number(argc, argv, "triangles", name ? 4000 : 600);
   const uint32_t frames = number(argc, argv, "frames", 1200);
   const uint32_t samples =
      name && !strcmp(name, "1x") ? 1 : number(argc, argv, "samples", 4);
   if (size < 64 || !triangles || !frames ||
       (samples != 1 && samples != 2 && samples != 4)) {
      fprintf(stderr, "see the comment at the start of %s\n", __FILE__);
      return 2;
   }
   /* As many covered pixels a triangle, whatever the count. */
   scale = name ? 0.05f : 0.2f;

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&instance_info, NULL, &instance));
   uint32_t count = 1;
   if (vkEnumeratePhysicalDevices(instance, &count, &pdev) < 0 || !count) {
      printf("SKIP: no device\n");
      return 77;
   }
   VkPhysicalDeviceVulkan12Properties p12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
   };
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &p12,
   };
   vkGetPhysicalDeviceProperties2(pdev, &props);
   vkGetPhysicalDeviceMemoryProperties(pdev, &memory);
   printf("%s, %s %s\n", props.properties.deviceName, p12.driverName,
          p12.driverInfo);
   if (props.properties.apiVersion < VK_API_VERSION_1_3) {
      printf("SKIP: no Vulkan 1.3\n");
      return 77;
   }

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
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
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
   };
   CHECK(vkCreateDevice(pdev, &device_info, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(vkCreateCommandPool(dev, &pool_info, NULL, &pool));
   const VkPushConstantRange push = {VK_SHADER_STAGE_VERTEX_BIT, 0,
                                     sizeof(scale)};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   CHECK(vkCreatePipelineLayout(dev, &layout_info, NULL, &draw_layout));

   int status;
   if (!name) {
      const VkPhysicalDeviceLimits *limits = &props.properties.limits;
      status = check_values(size, triangles, &p12,
                            limits->framebufferColorSampleCounts &
                               limits->framebufferDepthSampleCounts &
                               limits->framebufferStencilSampleCounts &
                               limits->sampledImageColorSampleCounts &
                               limits->sampledImageDepthSampleCounts &
                               limits->sampledImageStencilSampleCounts);
   } else {
      const bool all = !strcmp(name, "all"), both = !strcmp(name, "both");
      const bool color = all || both || !strcmp(name, "color");
      const bool depth = all || both || !strcmp(name, "depth");
      const bool stencil = all || !strcmp(name, "stencil");
      if (!color && !depth && !stencil && strcmp(name, "1x") &&
          strcmp(name, "none")) {
         fprintf(stderr, "bench=%s?\n", name);
         return 2;
      }
      const char *mode = option(argc, argv, "mode", "zero");
      const VkResolveModeFlagBits zs_mode =
         !strcmp(mode, "min")   ? VK_RESOLVE_MODE_MIN_BIT
         : !strcmp(mode, "max") ? VK_RESOLVE_MODE_MAX_BIT
                                : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
      const VkFormat zs_format =
         stencil || !strcmp(option(argc, argv, "format", "d32"), "d32s8")
            ? VK_FORMAT_D32_SFLOAT_S8_UINT
            : VK_FORMAT_D32_SFLOAT;
      const bool store = number(argc, argv, "store", 0);
      const VkImageUsageFlags sampled = VK_IMAGE_USAGE_SAMPLED_BIT;
      struct image ms[2] = {
         create_image(VK_FORMAT_R8G8B8A8_UNORM, samples, size, 1, 0),
         create_image(zs_format, samples, size, 1, 0),
      };
      struct image one[2];
      if (color)
         one[0] = create_image(VK_FORMAT_R8G8B8A8_UNORM, 1, size, 1, sampled);
      if (depth || stencil) {
         one[1] = create_image(
            zs_format, 1, number(argc, argv, "larger", 0) ? 2 * size : size, 1,
            sampled);
      }
      struct pass p = {
         .color = &ms[0],
         .zs = &ms[1],
         .one_color = color ? &one[0] : NULL,
         .one_zs = depth || stencil ? &one[1] : NULL,
         .zs_format = zs_format,
         .samples = samples,
         .triangles = triangles,
         .area = {{0, 0}, {size, size}},
         .color_mode =
            color ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE,
         .z_mode = depth ? zs_mode : VK_RESOLVE_MODE_NONE,
         .s_mode = stencil ? zs_mode : VK_RESOLVE_MODE_NONE,
         .use = number(argc, argv, "loaded", 0) ? TEST : WRITE,
         .store_color = store || samples == 1,
         .store_zs = store,
         .legacy = !strcmp(option(argc, argv, "api", "dynamic"), "renderpass"),
      };
      struct pipelines pipes = create_pipelines(samples, 1, zs_format);
      status = bench(&pipes, &p, size, frames,
                     props.properties.limits.timestampPeriod, name);
      destroy_pipelines(&pipes);
      destroy_image(&ms[0]);
      destroy_image(&ms[1]);
      if (color)
         destroy_image(&one[0]);
      if (depth || stencil)
         destroy_image(&one[1]);
   }

   vkDestroyPipelineLayout(dev, draw_layout, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   return status;
}
