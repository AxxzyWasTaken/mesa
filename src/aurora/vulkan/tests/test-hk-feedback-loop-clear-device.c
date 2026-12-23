/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A draw that samples, in a feedback loop, the depth or the stencil that its
 * pass cleared (run under the no-op DRM shim, one run per chip).
 *
 * A pass clears the depth and doesn't store it, and no draw tests or writes it.
 * Then the driver leaves the depth out of the pass. But a shader may also
 * sample it as a texture, in a feedback loop and after a barrier. The barrier
 * splits the pass, and the first stream has to store the clear, or the draw
 * gets what was in memory before the pass.
 *
 * Record such passes through the API and check that the clear is stored if a
 * draw may sample it, and that it's still left out if none does. Nothing is
 * submitted.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_feedback_loop_clear_shaders.h"
#include "hk_shader.h"
#include "vk_format.h"
#include "vk_physical_device.h"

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

static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

#define SIZE         256
#define COLOR_FORMAT VK_FORMAT_R8G8B8A8_UNORM
#define DEPTH        VK_IMAGE_ASPECT_DEPTH_BIT
#define STENCIL      VK_IMAGE_ASPECT_STENCIL_BIT

/* How the feedback loop is enabled. The pipeline has the flag for it, unless it
 * is dynamic state. */
enum loop {
   /* The draw doesn't sample the attachment. */
   NO_LOOP,
   /* The attachment has the feedback loop layout. */
   LAYOUT,
   /* The attachment has the general layout and says that it has a loop. */
   GENERAL,
   /* As LAYOUT, but the loop is dynamic state. */
   DYNAMIC,
   /* As LAYOUT, in a render pass object. */
   OBJECT,
};

static const struct test {
   const char *name;
   enum loop loop;
   VkFormat format;
   /* What the shader samples. */
   VkImageAspectFlags reads;
   /* What the pass loads. It clears the other aspects. */
   VkImageAspectFlags loaded;
   bool stored;
   /* No draw before the barrier. */
   bool empty;
} tests[] = {
   {"depth", LAYOUT, VK_FORMAT_D32_SFLOAT, DEPTH},
   {"16-bit depth", LAYOUT, VK_FORMAT_D16_UNORM, DEPTH},
   {"stencil", LAYOUT, VK_FORMAT_S8_UINT, STENCIL},
   {"depth of both", LAYOUT, VK_FORMAT_D32_SFLOAT_S8_UINT, DEPTH},
   {"stencil of both", LAYOUT, VK_FORMAT_D32_SFLOAT_S8_UINT, STENCIL},
   {"depth, stencil loaded", LAYOUT, VK_FORMAT_D32_SFLOAT_S8_UINT, DEPTH,
    .loaded = STENCIL},
   {"depth, general layout", GENERAL, VK_FORMAT_D32_SFLOAT, DEPTH},
   {"stencil, general layout", GENERAL, VK_FORMAT_S8_UINT, STENCIL},
   {"depth, dynamic loop", DYNAMIC, VK_FORMAT_D32_SFLOAT, DEPTH},
   {"depth of both, dynamic loop", DYNAMIC, VK_FORMAT_D32_SFLOAT_S8_UINT,
    DEPTH},
   {"stencil of both, dynamic loop", DYNAMIC, VK_FORMAT_D32_SFLOAT_S8_UINT,
    STENCIL},
   {"depth, render pass object", OBJECT, VK_FORMAT_D32_SFLOAT, DEPTH},
   {"stencil, render pass object", OBJECT, VK_FORMAT_S8_UINT, STENCIL},
   {"depth, no draw before", LAYOUT, VK_FORMAT_D32_SFLOAT, DEPTH,
    .empty = true},
   {"stored depth", LAYOUT, VK_FORMAT_D32_SFLOAT, DEPTH, .stored = true},
   {"loaded depth", LAYOUT, VK_FORMAT_D32_SFLOAT, DEPTH, .loaded = DEPTH,
    .stored = true},
   {"unused depth", NO_LOOP, VK_FORMAT_D32_SFLOAT},
   {"unused stencil", NO_LOOP, VK_FORMAT_S8_UINT},
   {"unused depth and stencil", NO_LOOP, VK_FORMAT_D32_SFLOAT_S8_UINT},
};

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static VkCommandPool pool;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout layout;
static VkDescriptorSet set;

static VkImageView
create_view(VkImage image, VkFormat format, VkImageAspectFlags aspects)
{
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspects, 0, 1, 0, 1},
   };
   VkImageView view;
   CHECK(PROC(CreateImageView)(device, &info, NULL, &view) == VK_SUCCESS);
   return view;
}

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
      .usage = aspects & VK_IMAGE_ASPECT_COLOR_BIT
                  ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                  : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT,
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
   t.view = create_view(t.image, format, aspects);
   return t;
}

static void
destroy_target(struct target *t)
{
   PROC(DestroyImageView)(device, t->view, NULL);
   PROC(DestroyImage)(device, t->image, NULL);
   PROC(FreeMemory)(device, t->memory, NULL);
}

static VkImageLayout
attachment_layout(const struct test *t)
{
   return t->loop == NO_LOOP || t->loop == GENERAL
             ? VK_IMAGE_LAYOUT_GENERAL
             : VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
}

static VkAttachmentLoadOp
load_op(const struct test *t, VkImageAspectFlags aspect)
{
   return t->loaded & aspect ? VK_ATTACHMENT_LOAD_OP_LOAD
                             : VK_ATTACHMENT_LOAD_OP_CLEAR;
}

static VkAttachmentStoreOp
store_op(const struct test *t)
{
   return t->stored ? VK_ATTACHMENT_STORE_OP_STORE
                    : VK_ATTACHMENT_STORE_OP_DONT_CARE;
}

static const VkPipelineStageFlags depth_stages =
   VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
   VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
static const VkDependencyFlags dependency_flags =
   VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_FEEDBACK_LOOP_BIT_EXT;

static VkRenderPass
create_render_pass(const struct test *t, VkSampleCountFlagBits samples)
{
   const VkAttachmentDescription atts[] = {
      {
         .format = COLOR_FORMAT,
         .samples = samples,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
         .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      },
      {
         .format = t->format,
         .samples = samples,
         .loadOp = load_op(t, DEPTH),
         .storeOp = store_op(t),
         .stencilLoadOp = load_op(t, STENCIL),
         .stencilStoreOp = store_op(t),
         .initialLayout = attachment_layout(t),
         .finalLayout = attachment_layout(t),
      },
   };
   const VkAttachmentReference color = {0, VK_IMAGE_LAYOUT_GENERAL};
   const VkAttachmentReference depth = {1, attachment_layout(t)};
   const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
      .pDepthStencilAttachment = &depth,
   };
   const VkSubpassDependency dependency = {
      .srcStageMask = depth_stages,
      .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
      .dependencyFlags = dependency_flags,
   };
   const VkRenderPassCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = ARRAY_SIZE(atts),
      .pAttachments = atts,
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = 1,
      .pDependencies = &dependency,
   };
   VkRenderPass pass;
   CHECK(PROC(CreateRenderPass)(device, &info, NULL, &pass) == VK_SUCCESS);
   return pass;
}

static VkPipeline
create_pipeline(const struct test *t, bool reads, VkSampleCountFlagBits samples,
                VkRenderPass pass)
{
#define CODE(name) {sizeof(name), name}
   static const struct code {
      size_t size;
      const uint32_t *words;
   } vertex = CODE(hk_feedback_loop_clear_vert),
     draw = CODE(hk_feedback_loop_clear_draw),
     fragment[2][2] = {
        {CODE(hk_feedback_loop_clear_frag),
         CODE(hk_feedback_loop_clear_frag_stencil)},
        {CODE(hk_feedback_loop_clear_frag_ms),
         CODE(hk_feedback_loop_clear_frag_ms_stencil)},
     };
   const struct code *const code[] = {
      &vertex, reads ? &fragment[samples > 1][t->reads == STENCIL] : &draw};
   VkPipelineShaderStageCreateInfo stages[2];
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i) {
      const VkShaderModuleCreateInfo module = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = code[i]->size,
         .pCode = code[i]->words,
      };
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT,
         .pName = "main",
      };
      CHECK(PROC(CreateShaderModule)(device, &module, NULL,
                                     &stages[i].module) == VK_SUCCESS);
   }
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {0, 0, SIZE, SIZE, 0, 1};
   /* Not the whole pass, so that no draw runs as a dispatch. */
   const VkRect2D scissor = {.extent = {SIZE, SIZE / 2}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = samples,
   };
   /* No draw tests or writes the depth or the stencil. */
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkDynamicState loop =
      VK_DYNAMIC_STATE_ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT;
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &loop,
   };
   const VkFormat color_format = COLOR_FORMAT;
   const VkImageAspectFlags aspects = vk_format_aspects(t->format);
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_format,
      .depthAttachmentFormat = aspects & DEPTH ? t->format : 0,
      .stencilAttachmentFormat = aspects & STENCIL ? t->format : 0,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = pass ? NULL : &rendering,
      .flags =
         reads && t->loop != DYNAMIC
            ? VK_PIPELINE_CREATE_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT
            : 0,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .pDynamicState = t->loop == DYNAMIC ? &dynamic : NULL,
      .layout = layout,
      .renderPass = pass,
   };
   VkPipeline pipeline;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &pipeline) == VK_SUCCESS);
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      PROC(DestroyShaderModule)(device, stages[i].module, NULL);
   return pipeline;
}

static void
begin(VkCommandBuffer cb, const struct test *t, VkRenderPass pass,
      VkFramebuffer framebuffer, const struct target *color,
      const struct target *depth)
{
   if (pass) {
      const VkClearValue clear[2] = {0};
      const VkRenderPassBeginInfo info = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = pass,
         .framebuffer = framebuffer,
         .renderArea.extent = {SIZE, SIZE},
         .clearValueCount = ARRAY_SIZE(clear),
         .pClearValues = clear,
      };
      PROC(CmdBeginRenderPass)(cb, &info, VK_SUBPASS_CONTENTS_INLINE);
      return;
   }
   const VkRenderingAttachmentInfo color_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = color->view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkAttachmentFeedbackLoopInfoEXT loop = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT,
      .feedbackLoopEnable = VK_TRUE,
   };
   VkRenderingAttachmentInfo zs[2];
   for (unsigned i = 0; i < ARRAY_SIZE(zs); ++i) {
      zs[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .pNext = t->loop == GENERAL ? &loop : NULL,
         .imageView = depth->view,
         .imageLayout = attachment_layout(t),
         .loadOp = load_op(t, i ? STENCIL : DEPTH),
         .storeOp = store_op(t),
      };
   }
   const VkImageAspectFlags aspects = vk_format_aspects(t->format);
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_info,
      .pDepthAttachment = aspects & DEPTH ? &zs[0] : NULL,
      .pStencilAttachment = aspects & STENCIL ? &zs[1] : NULL,
   };
   PROC(CmdBeginRendering)(cb, &info);
}

/* The aspects that a stream stores. */
static VkImageAspectFlags
stores(const struct hk_cs *cs)
{
   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
   return (zls.z_store ? DEPTH : 0) | (zls.s_store ? STENCIL : 0);
}

/* Whether a stream is still part of the command buffer. */
static bool
recorded(struct hk_cmd_buffer *cmd, const struct hk_cs *stream)
{
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs == stream)
         return true;
   }
   return false;
}

static void
check_pass(const struct test *t, enum agx_chip chip,
           VkSampleCountFlagBits samples)
{
   struct target color = create_target(COLOR_FORMAT, samples);
   struct target depth = create_target(t->format, samples);
   VkImageView read = VK_NULL_HANDLE;
   if (t->reads) {
      read = create_view(depth.image, t->format, t->reads);
      const VkDescriptorImageInfo image = {
         .imageView = read,
         .imageLayout = attachment_layout(t),
      };
      const VkWriteDescriptorSet write = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &image,
      };
      PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);
   }
   VkRenderPass pass = VK_NULL_HANDLE;
   VkFramebuffer framebuffer = VK_NULL_HANDLE;
   if (t->loop == OBJECT) {
      pass = create_render_pass(t, samples);
      const VkImageView views[] = {color.view, depth.view};
      const VkFramebufferCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = pass,
         .attachmentCount = ARRAY_SIZE(views),
         .pAttachments = views,
         .width = SIZE,
         .height = SIZE,
         .layers = 1,
      };
      CHECK(PROC(CreateFramebuffer)(device, &info, NULL, &framebuffer) ==
            VK_SUCCESS);
   }
   VkPipeline pipelines[2];
   for (unsigned i = 0; i < ARRAY_SIZE(pipelines); ++i)
      pipelines[i] = create_pipeline(t, i && t->reads, samples, pass);

   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin_info) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);

   begin(cb, t, pass, framebuffer, &color, &depth);
   struct hk_cs *const first = cmd->current_cs.gfx;
   CHECK(first && first->stats.cmds == 0);
   if (t->loop == DYNAMIC)
      PROC(CmdSetAttachmentFeedbackLoopEnableEXT)(cb, 0);
   if (!t->empty) {
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines[0]);
      PROC(CmdDraw)(cb, 3, 1, 0, 0);
      CHECK(first->stats.cmds == 1);
   }
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   };
   PROC(CmdPipelineBarrier)(cb, depth_stages,
                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                            dependency_flags, 1, &barrier, 0, NULL, 0, NULL);
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines[1]);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);
   if (t->loop == DYNAMIC)
      PROC(CmdSetAttachmentFeedbackLoopEnableEXT)(cb, t->reads);
   PROC(CmdDraw)(cb, 3, 1, 0, 0);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   const struct hk_cs *second = cmd->current_cs.gfx;
   CHECK(second && second->stats.cmds);
   if (pass)
      PROC(CmdEndRenderPass)(cb);
   else
      PROC(CmdEndRendering)(cb);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));

   /* A first stream without draws can become a fill of the image. The next one
    * can then use the same memory. */
   const bool filled = second == first || !recorded(cmd, first);
   const VkImageAspectFlags aspects = vk_format_aspects(t->format);
   const VkImageAspectFlags cleared = aspects & ~t->loaded;
   const VkImageAspectFlags kept = filled ? 0 : stores(first);
   /* The loop is declared for the attachment, here with both aspects. */
   const VkImageAspectFlags in_loop = t->loop == NO_LOOP ? 0 : aspects;
   const bool ok =
      t->empty
         ? filled || (kept & cleared & t->reads)
         : !filled && (t->stored || (kept & cleared) == (in_loop & cleared));
   printf("%s %ux %-30s %s, first stream stores%s%s%s%s\n", agx_chip_name(chip),
          samples, t->name,
          filled ? t->empty ? "filled" : "in one piece" : "split",
          kept & DEPTH ? " depth" : "", kept & STENCIL ? " stencil" : "",
          kept ? "" : " neither", ok ? "" : "   WRONG");
   failures += !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   for (unsigned i = 0; i < ARRAY_SIZE(pipelines); ++i)
      PROC(DestroyPipeline)(device, pipelines[i], NULL);
   PROC(DestroyFramebuffer)(device, framebuffer, NULL);
   PROC(DestroyRenderPass)(device, pass, NULL);
   PROC(DestroyImageView)(device, read, NULL);
   destroy_target(&depth);
   destroy_target(&color);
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
   const struct vk_device_extension_table *supported =
      &vk_physical_device_from_handle(pdev)->supported_extensions;
   const bool general_loops = supported->KHR_unified_image_layouts;
   const bool dynamic_loops =
      supported->EXT_attachment_feedback_loop_dynamic_state;

   const char *extensions[4];
   unsigned extension_count = 0;
   void *features;
   /* Vulkan allows a barrier inside dynamic rendering only with this. */
   VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR local_read = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
      .dynamicRenderingLocalRead = VK_TRUE,
   };
   features = &local_read;
   extensions[extension_count++] =
      VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME;
   VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT loops = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT,
      .pNext = features,
      .attachmentFeedbackLoopLayout = VK_TRUE,
   };
   features = &loops;
   extensions[extension_count++] =
      VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME;
   VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR unified = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR,
      .pNext = features,
      .unifiedImageLayouts = VK_TRUE,
   };
   if (general_loops) {
      features = &unified;
      extensions[extension_count++] =
         VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME;
   }
   VkPhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT dynamic = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_FEATURES_EXT,
      .pNext = features,
      .attachmentFeedbackLoopDynamicState = VK_TRUE,
   };
   if (dynamic_loops) {
      features = &dynamic;
      extensions[extension_count++] =
         VK_EXT_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_EXTENSION_NAME;
   }
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = features,
      .dynamicRendering = VK_TRUE,
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .enabledExtensionCount = extension_count,
      .ppEnabledExtensionNames = extensions,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .pEnabledFeatures =
         &(VkPhysicalDeviceFeatures){.sampleRateShading = VK_TRUE},
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   const enum agx_chip chip = hk_device_from_handle(device)->dev.chip;

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);
   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_layout_info, NULL,
                                         &set_layout) == VK_SUCCESS);
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1};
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

   for (unsigned samples = 1; samples <= 4; samples *= 4) {
      for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
         context = tests[i].name;
         if ((tests[i].loop == GENERAL && !general_loops) ||
             (tests[i].loop == DYNAMIC && !dynamic_loops)) {
            printf("%s %ux %-30s not supported\n", agx_chip_name(chip), samples,
                   tests[i].name);
            continue;
         }
         check_pass(&tests[i], chip, samples);
      }
   }

   context = "teardown";
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
