/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A draw that reads, as an input attachment, what an earlier render pass left
 * in it (run under the no-op DRM shim, one run per chip).
 *
 * The driver runs a pass in the tiles of the one before it if both have the
 * same attachments. It does so while it records one command buffer, and at the
 * submission of several. The attachments then reach memory only at the end of
 * the last pass. If a shader of a later pass reads one from the tile, that is
 * fine. If it reads it as a texture, it gets what was in memory before the
 * first pass, unless the passes stay apart.
 *
 * No barrier has to tell the driver of such a read. Load operations come before
 * every access of the pass, so the application only orders the load operation,
 * an attachment access, after the earlier pass.
 *
 * Record such passes through the API and check that they stay together exactly
 * if they may. Nothing is submitted, but the command buffers go through the
 * packing of a submission.
 */
#include "agx_tilebuffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_pass_merge.h"
#include "hk_queue.h"
#include "hk_read_cleared_input_shaders.h"
#include "hk_render_pack.h"
#include "hk_shader.h"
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

#define SIZE      256
#define COLORS    2
#define MAX_DRAWS 8

enum kind {
   /* Dynamic rendering. What the second pass reads is an attachment of it. */
   LOCAL_READ,
   /* Render pass objects. The second pass only has it as an input attachment. */
   INPUT_ONLY,
   /* Render pass objects. The second pass has it as an input attachment and as
    * another one, so its layout is that of a feedback loop. */
   FEEDBACK,
};

enum read { COLOR, DEPTH, STENCIL };

/* What the first pass does with what the second one reads. */
enum before { DRAWS, CLEARS, KEEPS };

/* Every pass draws the first color. The second pass reads the second color, the
 * depth or the stencil, always as the second input attachment. */
static const struct test {
   const char *name;
   enum kind kind;
   enum read reads;
   enum before before;
   /* The shader that reads also writes the depth. No program does that and
    * reads an attachment from the tile. */
   bool writes_depth;
   /* The first color isn't an input attachment. Otherwise it is, and the driver
    * doesn't know which one a shader reads that also writes the depth. */
   bool one_input;
   /* The second pass doesn't store what it reads. */
   bool unstored;
   /* The first pass has no draws, it only clears. */
   bool clear_only;
   /* Another pass between the two, which only draws the first color. */
   bool between;
   /* The barrier between the passes is for all accesses, not only for those of
    * attachments. */
   bool full_barrier;
   /* Both passes draw with the pipeline that reads. It also writes what it
    * reads. Nothing is bound in the second pass. */
   bool one_pipeline;
   /* It is one pass, which is suspended and resumed. */
   bool suspended;
   /* The barrier inside a suspended pass comes after it is resumed. */
   bool late_barrier;
} tests[] = {
   {"drawn color", LOCAL_READ, COLOR, DRAWS},
   {"drawn color, writes depth", LOCAL_READ, COLOR, DRAWS,
    .writes_depth = true},
   {"drawn color, writes depth, not stored", LOCAL_READ, COLOR, DRAWS,
    .writes_depth = true, .unstored = true},
   {"drawn color, writes depth, pass between", LOCAL_READ, COLOR, DRAWS,
    .writes_depth = true, .between = true},
   {"drawn color, writes depth, one pipeline", LOCAL_READ, COLOR, DRAWS,
    .writes_depth = true, .one_pipeline = true},
   {"drawn color, writes depth, full barrier", LOCAL_READ, COLOR, DRAWS,
    .writes_depth = true, .full_barrier = true},
   {"cleared color", LOCAL_READ, COLOR, CLEARS},
   {"cleared color, writes depth", LOCAL_READ, COLOR, CLEARS,
    .writes_depth = true},
   {"cleared color, no draws, writes depth", LOCAL_READ, COLOR, CLEARS,
    .writes_depth = true, .clear_only = true},
   {"drawn color, one input, writes depth", LOCAL_READ, COLOR, DRAWS,
    .writes_depth = true, .one_input = true},
   {"kept color, one input, writes depth", LOCAL_READ, COLOR, KEEPS,
    .writes_depth = true, .one_input = true},
   {"kept color, one input, pass between", LOCAL_READ, COLOR, KEEPS,
    .writes_depth = true, .one_input = true, .between = true},
   {"kept color", LOCAL_READ, COLOR, KEEPS},
   {"kept color, writes depth", LOCAL_READ, COLOR, KEEPS, .writes_depth = true},
   {"drawn depth", LOCAL_READ, DEPTH, DRAWS},
   {"drawn depth, not stored", LOCAL_READ, DEPTH, DRAWS, .unstored = true},
   {"cleared depth", LOCAL_READ, DEPTH, CLEARS},
   {"kept depth", LOCAL_READ, DEPTH, KEEPS},
   {"drawn stencil", LOCAL_READ, STENCIL, DRAWS},
   {"cleared stencil", LOCAL_READ, STENCIL, CLEARS},
   {"kept stencil", LOCAL_READ, STENCIL, KEEPS},

   {"drawn color, input only", INPUT_ONLY, COLOR, DRAWS},
   {"drawn color, input only, writes depth", INPUT_ONLY, COLOR, DRAWS,
    .writes_depth = true},
   {"drawn color, input only, pass between", INPUT_ONLY, COLOR, DRAWS,
    .between = true},
   {"cleared color, input only", INPUT_ONLY, COLOR, CLEARS},
   {"cleared color, input only, no draws", INPUT_ONLY, COLOR, CLEARS,
    .clear_only = true},
   {"kept color, input only", INPUT_ONLY, COLOR, KEEPS},
   {"drawn depth, input only", INPUT_ONLY, DEPTH, DRAWS},
   {"cleared depth, input only", INPUT_ONLY, DEPTH, CLEARS},
   {"kept depth, input only", INPUT_ONLY, DEPTH, KEEPS},
   {"drawn stencil, input only", INPUT_ONLY, STENCIL, DRAWS},
   {"cleared stencil, input only", INPUT_ONLY, STENCIL, CLEARS},
   {"kept stencil, input only", INPUT_ONLY, STENCIL, KEEPS},

   {"drawn color, feedback, writes depth", FEEDBACK, COLOR, DRAWS,
    .writes_depth = true},

   {"drawn color, suspended", LOCAL_READ, COLOR, DRAWS, .suspended = true},
   {"drawn color, suspended, writes depth", LOCAL_READ, COLOR, DRAWS,
    .writes_depth = true, .suspended = true},
   {"drawn color, suspended, writes depth, late", LOCAL_READ, COLOR, DRAWS,
    .writes_depth = true, .suspended = true, .late_barrier = true},
   {"cleared color, suspended", LOCAL_READ, COLOR, CLEARS, .suspended = true},
   {"cleared color, suspended, writes depth", LOCAL_READ, COLOR, CLEARS,
    .writes_depth = true, .suspended = true},
   {"kept color, suspended, one input", LOCAL_READ, COLOR, KEEPS,
    .writes_depth = true, .one_input = true, .suspended = true},
   {"drawn depth, suspended", LOCAL_READ, DEPTH, DRAWS, .suspended = true},
   {"cleared depth, suspended", LOCAL_READ, DEPTH, CLEARS, .suspended = true},
   {"kept depth, suspended", LOCAL_READ, DEPTH, KEEPS, .suspended = true},
   {"cleared stencil, suspended", LOCAL_READ, STENCIL, CLEARS,
    .suspended = true},
};

static const char *const draw_names[] = {
   "direct draw",
   "indirect draw",
   "count draw",
   /* With line stippling, no chip builds the draws on the GPU. */
   "count draw, stippled",
};

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

/* What the indirect buffer has. */
struct indirect {
   VkDrawIndirectCommand draws[MAX_DRAWS];
   uint32_t count;
};

static struct target colors[COLORS], depth;
static VkBuffer indirect_buffer;
static VkDeviceMemory indirect_memory;
static VkCommandPool pool;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout layout;
static VkDescriptorSet set;

#define COLOR_FORMAT VK_FORMAT_R8G8B8A8_UNORM

/* The first pass and the one between, and the one that reads. */
enum { FIRST, BETWEEN, SECOND, PASSES };

/* What is drawn: the first color, also what is read later, or the draw that
 * reads. */
enum { PLAIN, WRITE, READ, PIPELINES };

static VkFormat
depth_format(const struct test *t)
{
   return t->reads == STENCIL ? VK_FORMAT_D32_SFLOAT_S8_UINT
                              : VK_FORMAT_D32_SFLOAT;
}

static VkDeviceMemory
allocate(const VkMemoryRequirements *req, uint32_t type)
{
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req->size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &info, NULL, &memory) == VK_SUCCESS);
   return memory;
}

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
      .usage = VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
               (aspects & VK_IMAGE_ASPECT_DEPTH_BIT
                   ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                   : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &t.image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, t.image, &req);
   t.memory = allocate(&req, ffs(req.memoryTypeBits) - 1);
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

/* The load and store operations of an attachment. what: what the tests read of
 * it. A resumed pass has those of the suspended one. */
static VkAttachmentLoadOp
load_op(const struct test *t, unsigned pass, enum read what)
{
   return t->before == CLEARS && t->reads == what &&
                (pass == FIRST || t->suspended)
             ? VK_ATTACHMENT_LOAD_OP_CLEAR
             : VK_ATTACHMENT_LOAD_OP_LOAD;
}

static VkAttachmentStoreOp
store_op(const struct test *t, unsigned pass, enum read what)
{
   return t->unstored && t->reads == what && pass == SECOND
             ? VK_ATTACHMENT_STORE_OP_DONT_CARE
             : VK_ATTACHMENT_STORE_OP_STORE;
}

/* What orders a pass after the one before it. */
static VkMemoryBarrier
barrier(const struct test *t, VkPipelineStageFlags *stages)
{
   *stages = t->full_barrier ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
                             : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                  VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
   const VkAccessFlags writes = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   return (VkMemoryBarrier){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = writes,
      .dstAccessMask =
         writes | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
         (t->full_barrier ? VK_ACCESS_INPUT_ATTACHMENT_READ_BIT : 0),
   };
}

static VkRenderPass
create_render_pass(const struct test *t, unsigned index,
                   VkSampleCountFlagBits samples)
{
   VkAttachmentDescription atts[COLORS + 1];
   VkAttachmentReference refs[COLORS + 1];
   for (unsigned i = 0; i <= COLORS; ++i) {
      const enum read what = i == COLORS ? DEPTH : COLOR;
      const bool other = i == 0;
      atts[i] = (VkAttachmentDescription){
         .format = i == COLORS ? depth_format(t) : COLOR_FORMAT,
         .samples = samples,
         .loadOp = other ? VK_ATTACHMENT_LOAD_OP_LOAD : load_op(t, index, what),
         .storeOp =
            other ? VK_ATTACHMENT_STORE_OP_STORE : store_op(t, index, what),
         .stencilLoadOp = load_op(t, index, STENCIL),
         .stencilStoreOp = store_op(t, index, STENCIL),
         .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
         .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      refs[i] = (VkAttachmentReference){i, VK_IMAGE_LAYOUT_GENERAL};
   }
   const VkAttachmentReference inputs[] = {
      {VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED},
      refs[t->reads == COLOR ? 1 : COLORS],
   };
   const bool reads = index == SECOND;
   const bool input_only = reads && t->kind == INPUT_ONLY;
   const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .inputAttachmentCount = reads ? ARRAY_SIZE(inputs) : 0,
      .pInputAttachments = inputs,
      .colorAttachmentCount = input_only && t->reads == COLOR ? 1 : COLORS,
      .pColorAttachments = refs,
      .pDepthStencilAttachment =
         input_only && t->reads != COLOR ? NULL : &refs[COLORS],
   };
   VkPipelineStageFlags stages;
   const VkMemoryBarrier access = barrier(t, &stages);
   const VkSubpassDependency dependency = {
      .srcSubpass = VK_SUBPASS_EXTERNAL,
      .srcStageMask = stages,
      .dstStageMask = stages,
      .srcAccessMask = access.srcAccessMask,
      .dstAccessMask = access.dstAccessMask,
   };
   const VkRenderPassCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = COLORS + 1,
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

/* The input attachments of dynamic rendering: the colors by default, only the
 * second one, or the depth or the stencil as the second one. */
static const uint32_t no_color_inputs[COLORS] = {VK_ATTACHMENT_UNUSED,
                                                 VK_ATTACHMENT_UNUSED};
static const uint32_t one_color_input[COLORS] = {VK_ATTACHMENT_UNUSED, 1};
static const uint32_t second_input = 1;

static VkRenderingInputAttachmentIndexInfoKHR
input_indices(const struct test *t)
{
   return (VkRenderingInputAttachmentIndexInfoKHR){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR,
      .colorAttachmentCount = COLORS,
      .pColorAttachmentInputIndices = t->reads != COLOR ? no_color_inputs
                                      : t->one_input    ? one_color_input
                                                        : NULL,
      .pDepthInputAttachmentIndex = t->reads == DEPTH ? &second_input : NULL,
      .pStencilInputAttachmentIndex =
         t->reads == STENCIL ? &second_input : NULL,
   };
}

static VkPipeline
create_pipeline(const struct test *t, unsigned kind,
                VkSampleCountFlagBits samples, VkRenderPass pass)
{
#define CODE(name) {sizeof(name), name}
   static const struct code {
      size_t size;
      const uint32_t *words;
   } vertex = CODE(hk_read_cleared_input_vert),
     draw = CODE(hk_read_cleared_input_draw),
     fragment[2][4] = {
        {CODE(hk_read_cleared_input_frag),
         CODE(hk_read_cleared_input_frag_depth),
         CODE(hk_read_cleared_input_frag_both),
         CODE(hk_read_cleared_input_frag_stencil)},
        {CODE(hk_read_cleared_input_frag_ms),
         CODE(hk_read_cleared_input_frag_ms_depth),
         CODE(hk_read_cleared_input_frag_ms_both),
         CODE(hk_read_cleared_input_frag_ms_stencil)},
     };
   const unsigned shader = t->reads == STENCIL ? 3
                           : t->one_pipeline   ? 2
                                               : t->writes_depth;
   const struct code *const code[] = {
      &vertex, kind == READ ? &fragment[samples > 1][shader] : &draw};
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
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   /* A part of the pass: a full one could run as a dispatch instead. */
   const VkRect2D scissor = {.extent = {SIZE / 2, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = samples,
   };
   const bool depth_write =
      kind == READ ? t->writes_depth : kind == WRITE && t->reads == DEPTH;
   const VkStencilOpState replace = {
      .failOp = VK_STENCIL_OP_REPLACE,
      .passOp = VK_STENCIL_OP_REPLACE,
      .depthFailOp = VK_STENCIL_OP_REPLACE,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = 0xff,
      .reference = 1,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = depth_write,
      .depthWriteEnable = depth_write,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      .stencilTestEnable = kind == WRITE && t->reads == STENCIL,
      .front = replace,
      .back = replace,
   };
   const VkPipelineColorBlendAttachmentState blend[COLORS] = {
      {.colorWriteMask = 0xf},
      {.colorWriteMask =
          (kind == WRITE && t->reads == COLOR) || t->one_pipeline ? 0xf : 0},
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount =
         kind == READ && t->kind == INPUT_ONLY && t->reads == COLOR ? 1
                                                                    : COLORS,
      .pAttachments = blend,
   };
   const VkDynamicState stipple = VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT;
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &stipple,
   };
   const VkRenderingInputAttachmentIndexInfoKHR inputs = input_indices(t);
   const VkFormat formats[COLORS] = {COLOR_FORMAT, COLOR_FORMAT};
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .pNext = kind == READ ? &inputs : NULL,
      .colorAttachmentCount = COLORS,
      .pColorAttachmentFormats = formats,
      .depthAttachmentFormat = depth_format(t),
      .stencilAttachmentFormat =
         t->reads == STENCIL ? depth_format(t) : VK_FORMAT_UNDEFINED,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = pass ? NULL : &rendering,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .pDynamicState = &dynamic,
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
begin_pass(VkCommandBuffer cb, const struct test *t, unsigned index,
           VkRenderPass pass, VkFramebuffer framebuffer)
{
   if (pass) {
      const VkClearValue clear[COLORS + 1] = {0};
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
   VkRenderingAttachmentInfo atts[COLORS + 2];
   for (unsigned i = 0; i < ARRAY_SIZE(atts); ++i) {
      const enum read what = i < COLORS ? COLOR : i == COLORS ? DEPTH : STENCIL;
      atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = i < COLORS ? colors[i].view : depth.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = i ? load_op(t, index, what) : VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = i ? store_op(t, index, what) : VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = !t->suspended     ? 0
               : index == SECOND ? VK_RENDERING_RESUMING_BIT
                                 : VK_RENDERING_SUSPENDING_BIT,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = COLORS,
      .pColorAttachments = atts,
      .pDepthAttachment = &atts[COLORS],
      .pStencilAttachment = t->reads == STENCIL ? &atts[COLORS + 1] : NULL,
   };
   PROC(CmdBeginRendering)(cb, &info);
}

static void
end_pass(VkCommandBuffer cb, VkRenderPass pass)
{
   if (pass)
      PROC(CmdEndRenderPass)(cb);
   else
      PROC(CmdEndRendering)(cb);
}

static struct hk_cmd_buffer *
begin_commands(VkCommandBuffer *cb)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(*cb, &info) == VK_SUCCESS);
   return hk_cmd_buffer_from_handle(*cb);
}

/* A barrier inside a pass, for a read of what the pass drew. */
static void
barrier_in_pass(VkCommandBuffer cb)
{
   const VkMemoryBarrier access = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
   };
   PROC(CmdPipelineBarrier)(cb,
                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                               VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT, 1, &access, 0, NULL, 0,
                            NULL);
}

static void
barrier_between(VkCommandBuffer cb, const struct test *t)
{
   /* A render pass object has it as a dependency. */
   if (t->kind != LOCAL_READ || t->suspended)
      return;
   VkPipelineStageFlags stages;
   const VkMemoryBarrier access = barrier(t, &stages);
   PROC(CmdPipelineBarrier)(cb, stages, stages, 0, 1, &access, 0, NULL, 0,
                            NULL);
}

/* Whether a submission of the command buffers runs their passes in one
 * render. */
static bool
packed(const VkCommandBuffer *cbs, unsigned count)
{
   VkQueue handle;
   PROC(GetDeviceQueue)(device, 0, 0, &handle);
   struct hk_queue *queue =
      container_of(vk_queue_from_handle(handle), struct hk_queue, vk);
   struct vk_command_buffer *cmds[2];
   CHECK(count <= ARRAY_SIZE(cmds));
   for (unsigned i = 0; i < count; ++i)
      cmds[i] = vk_command_buffer_from_handle(cbs[i]);
   const struct vk_queue_submit submit = {
      .command_buffers = cmds,
      .command_buffer_count = count,
   };
   struct vk_queue_submit result;
   if (!hk_render_pack_runs(dev, queue, &submit, &result))
      return false;
   bool found = false;
   for (unsigned i = 0; i < result.command_buffer_count; ++i) {
      const struct hk_cmd_buffer *cmd = (void *)result.command_buffers[i];
      list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node)
         found |= cs->type == HK_CS_VDM && cs->render_pack_members > 1;
   }
   hk_queue_rpack_free_packets(queue);
   return found;
}

/* Whether a stream that ended before the pass did stores what is read. */
static bool
stores(const struct test *t, const struct hk_cs *cs)
{
   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
   return (t->reads != DEPTH || zls.z_store) &&
          (t->reads != STENCIL || zls.s_store) &&
          cs->cr.eot.main.usc == cs->cr.eot.partial.usc;
}

static void
record_draw(VkCommandBuffer cb, unsigned kind)
{
   if (kind == 0)
      PROC(CmdDraw)(cb, 3, 1, 0, 0);
   else if (kind == 1)
      PROC(CmdDrawIndirect)(cb, indirect_buffer, 0, 1, 0);
   else
      PROC(CmdDrawIndirectCount)(cb, indirect_buffer, 0, indirect_buffer,
                                 offsetof(struct indirect, count), MAX_DRAWS,
                                 sizeof(VkDrawIndirectCommand));
}

struct setup {
   VkRenderPass passes[PASSES];
   VkFramebuffer framebuffers[PASSES];
   VkPipeline pipelines[PIPELINES];
};

/* Records the passes in one command buffer or in two and checks whether they
 * stay together. */
static void
check_passes(const struct test *t, const struct setup *s,
             VkSampleCountFlagBits samples, bool two_buffers, unsigned kind)
{
   const enum agx_chip chip = dev->dev.chip;
   VkCommandBuffer cbs[2];
   VkCommandBuffer cb;
   struct hk_cmd_buffer *cmd = begin_commands(&cbs[0]);
   cb = cbs[0];

   begin_pass(cb, t, FIRST, s->passes[FIRST], s->framebuffers[FIRST]);
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                         s->pipelines[t->one_pipeline      ? READ
                                      : t->before == DRAWS ? WRITE
                                                           : PLAIN]);
   if (t->one_pipeline) {
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                  0, 1, &set, 0, NULL);
   }
   PROC(CmdSetLineStippleEnableEXT)(cb, false);
   /* Draw >24 vertices (> HK_FS2CS_MAX_TRIS; extra vertices are degenerate) so
    * single-draw passes with untouched depth stay on the VDM render path and
    * exercise pass merge instead of lowering to FS2CS. */
   if (!t->clear_only)
      PROC(CmdDraw)(cb, 27, 1, 0, 0);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   struct hk_cs *first = cmd->current_cs.gfx;
   CHECK(first && first->stats.cmds == !t->clear_only);
   const struct agx_tilebuffer_layout tib = cmd->state.gfx.render.tilebuffer;
   const bool precise_store = cmd->state.gfx.render.zls_precise;
   if (t->suspended && t->before == DRAWS && !t->late_barrier)
      barrier_in_pass(cb);
   end_pass(cb, s->passes[FIRST]);

   if (t->between) {
      barrier_between(cb, t);
      begin_pass(cb, t, BETWEEN, s->passes[BETWEEN], s->framebuffers[BETWEEN]);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            s->pipelines[PLAIN]);
      PROC(CmdDraw)(cb, 27, 1, 0, 0);
      end_pass(cb, s->passes[BETWEEN]);
   }
   if (two_buffers) {
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      cmd = begin_commands(&cbs[1]);
      cb = cbs[1];
   }

   barrier_between(cb, t);
   begin_pass(cb, t, SECOND, s->passes[SECOND], s->framebuffers[SECOND]);
   /* The driver may also let the second pass do the clear of an empty one, or
    * have it done before. */
   bool cleared_before = false;
   if (t->clear_only && !two_buffers) {
      const struct hk_rendering_state *render = &cmd->state.gfx.render;
      const struct hk_attachment *att = &render->color_att[1];
      first = cmd->current_cs.gfx;
      CHECK(first && first->stats.cmds == 0);
      cleared_before = render->color_att_count < 2 || !att->iview ||
                       att->load_op != VK_ATTACHMENT_LOAD_OP_CLEAR;
   }
   const bool joined = cmd->current_cs.gfx == first;
   if (t->suspended && t->before == DRAWS && t->late_barrier)
      barrier_in_pass(cb);
   if (!t->one_pipeline || two_buffers) {
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            s->pipelines[READ]);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                  0, 1, &set, 0, NULL);
   }
   if (t->kind == LOCAL_READ && (t->reads != COLOR || t->one_input)) {
      const VkRenderingInputAttachmentIndexInfoKHR inputs = input_indices(t);
      PROC(CmdSetRenderingInputAttachmentIndicesKHR)(cb, &inputs);
   }
   PROC(CmdSetLineStippleEnableEXT)(cb, kind == 3);
   /* With one pipeline, a second draw would need a barrier. */
   const unsigned draws = t->one_pipeline ? 1 : 2;
   struct hk_cs *cs[2];
   bool tile = false;
   for (unsigned draw = 0; draw < draws; ++draw) {
      record_draw(cb, kind);
      if (vk_command_buffer_has_error(&cmd->vk)) {
         printf("%s %ux %-44s %s, %-20s doesn't record   WRONG\n",
                agx_chip_name(chip), samples, t->name,
                two_buffers ? "2 buffers" : "1 buffer ", draw_names[kind]);
         failures++;
         goto out;
      }
      const struct hk_linked_shader *linked =
         cmd->state.gfx.linked[MESA_SHADER_FRAGMENT];
      CHECK(linked && cmd->current_cs.gfx);
      CHECK(!draw || linked->uses_local_read_tile == tile);
      tile = linked->uses_local_read_tile;
      cs[draw] = cmd->current_cs.gfx;
   }
   end_pass(cb, s->passes[SECOND]);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   /* What the chip and the driver do with such passes if no draw reads. */
   const bool one_pass = (t->suspended || t->clear_only) && !two_buffers;
   const bool in_tiles =
      one_pass ||
      (hk_pass_merge_supported(chip) && !agx_tilebuffer_spills(&tib) &&
       (samples == 1 ||
        hk_msaa_pass_merge_supported(chip, dev->dev.params.chip_id, samples,
                                     tib.sample_size_B)));
   bool may_join = in_tiles && t->kind != FEEDBACK && !t->full_barrier;
   /* Command buffers whose passes have the same attachments, and the same store
    * operations but for a color that the last one drops. */
   if (two_buffers && (t->kind != LOCAL_READ || t->clear_only ||
                       (t->unstored && t->reads != COLOR)))
      may_join = false;
   /* Only some chips can leave out the store of the depth at the end of a
    * stream whose earlier part has it. */
   if (t->unstored && t->reads != COLOR && !precise_store)
      may_join = false;
   /* A barrier at the end of a suspended pass ends its stream. */
   if (t->suspended && t->before == DRAWS && !t->late_barrier)
      may_join = false;
   const bool old_memory = (t->before != KEEPS && !cleared_before) && !tile;
   /* The next stream can have the memory of one without draws. */
   const bool same =
      cs[0] == first && (!t->clear_only || cs[0]->g17p_pass_begins);
   const bool together = two_buffers ? packed(cbs, 2) : same;
   /* On M1 and M2, the dispatch for a count draw keeps command buffers
    * apart. */
   const bool may_stay_apart =
      two_buffers && kind >= 2 && agx_chip_is_agx2(chip);
   /* A barrier for the read lets the passes join until the draw. */
   const bool joins = two_buffers || t->full_barrier || joined == may_join;
   /* A stream that was split stores what the draw reads. One that nothing
    * joined ended with its pass. */
   const bool stored = !joined || t->clear_only || same || stores(t, first);
   const bool once = draws == 1 || cs[1] == cs[0];
   const bool ok = (together == (may_join && !old_memory) ||
                    (may_stay_apart && !together)) &&
                   joins && stored && once;
   printf("%s %ux %-44s %s, %-20s reads %s: %s%s%s%s%s\n", agx_chip_name(chip),
          samples, t->name, two_buffers ? "2 buffers" : "1 buffer ",
          draw_names[kind], tile ? "the tile" : "memory  ",
          together ? "together" : "apart   ",
          joins    ? ""
          : joined ? ", unexpectedly joined"
                   : ", never joined",
          stored ? "" : ", not stored", once ? "" : ", split again",
          ok ? "" : "   WRONG");
   failures += !ok;

out:
   for (unsigned i = 0; i <= two_buffers; ++i)
      PROC(FreeCommandBuffers)(device, pool, 1, &cbs[i]);
}

static void
check(const struct test *t, VkSampleCountFlagBits samples)
{
   for (unsigned i = 0; i < COLORS; ++i)
      colors[i] = create_target(COLOR_FORMAT, samples);
   depth = create_target(depth_format(t), samples);
   VkImageView read = colors[1].view;
   if (t->reads != COLOR) {
      read = create_view(depth.image, depth_format(t),
                         t->reads == DEPTH ? VK_IMAGE_ASPECT_DEPTH_BIT
                                           : VK_IMAGE_ASPECT_STENCIL_BIT);
   }
   const VkDescriptorImageInfo input = {
      .imageView = read,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .pImageInfo = &input,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);

   struct setup s = {0};
   if (t->kind != LOCAL_READ) {
      for (unsigned i = 0; i < PASSES; ++i)
         s.passes[i] = create_render_pass(t, i, samples);
      const VkImageView views[COLORS + 1] = {colors[0].view, colors[1].view,
                                             depth.view};
      for (unsigned i = 0; i < PASSES; ++i) {
         const VkFramebufferCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = s.passes[i],
            .attachmentCount = ARRAY_SIZE(views),
            .pAttachments = views,
            .width = SIZE,
            .height = SIZE,
            .layers = 1,
         };
         CHECK(PROC(CreateFramebuffer)(device, &info, NULL,
                                       &s.framebuffers[i]) == VK_SUCCESS);
      }
   }
   for (unsigned i = 0; i < PIPELINES; ++i) {
      s.pipelines[i] =
         create_pipeline(t, i, samples, s.passes[i == READ ? SECOND : FIRST]);
   }

   for (unsigned buffers = 1; buffers <= 2; ++buffers) {
      for (unsigned kind = 0; kind < ARRAY_SIZE(draw_names); ++kind)
         check_passes(t, &s, samples, buffers == 2, kind);
   }

   for (unsigned i = 0; i < PIPELINES; ++i)
      PROC(DestroyPipeline)(device, s.pipelines[i], NULL);
   for (unsigned i = 0; i < PASSES; ++i) {
      PROC(DestroyFramebuffer)(device, s.framebuffers[i], NULL);
      PROC(DestroyRenderPass)(device, s.passes[i], NULL);
   }
   if (t->reads != COLOR)
      PROC(DestroyImageView)(device, read, NULL);
   for (unsigned i = 0; i < COLORS; ++i)
      destroy_target(&colors[i]);
   destroy_target(&depth);
}

static void
check_secondary_cb_local_read(void)
{
   const struct test t = {
      .name = "secondary local read color",
      .kind = LOCAL_READ,
      .reads = COLOR,
      .before = DRAWS,
   };
   const VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;

   for (unsigned i = 0; i < COLORS; ++i)
      colors[i] = create_target(COLOR_FORMAT, samples);
   depth = create_target(depth_format(&t), samples);

   const VkDescriptorImageInfo input = {
      .imageView = colors[1].view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .pImageInfo = &input,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);

   VkPipeline pipe_write = create_pipeline(&t, WRITE, samples, VK_NULL_HANDLE);
   VkPipeline pipe_read = create_pipeline(&t, READ, samples, VK_NULL_HANDLE);

   const VkCommandBufferAllocateInfo sec_alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer sec = VK_NULL_HANDLE;
   CHECK(PROC(AllocateCommandBuffers)(device, &sec_alloc, &sec) == VK_SUCCESS);

   const VkFormat fmts[COLORS] = {COLOR_FORMAT, COLOR_FORMAT};
   const VkCommandBufferInheritanceRenderingInfo inh_render = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .colorAttachmentCount = COLORS,
      .pColorAttachmentFormats = fmts,
      .depthAttachmentFormat = depth_format(&t),
      .rasterizationSamples = samples,
   };
   const VkCommandBufferInheritanceInfo inh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &inh_render,
   };
   const VkCommandBufferBeginInfo sec_begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT |
               VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
      .pInheritanceInfo = &inh,
   };
   CHECK(PROC(BeginCommandBuffer)(sec, &sec_begin) == VK_SUCCESS);
   PROC(CmdSetLineStippleEnableEXT)(sec, VK_FALSE);
   PROC(CmdBindPipeline)(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_write);
   PROC(CmdDraw)(sec, 27, 1, 0, 0);

   /* Color-only BY_REGION local-read barrier (e.g. DXVK copyImageInline). */
   const VkMemoryBarrier color_lr = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
   };
   PROC(CmdPipelineBarrier)(sec, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT, 1, &color_lr, 0, NULL,
                            0, NULL);

   PROC(CmdBindPipeline)(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_read);
   PROC(CmdBindDescriptorSets)(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);
   PROC(CmdDraw)(sec, 27, 1, 0, 0);
   CHECK(PROC(EndCommandBuffer)(sec) == VK_SUCCESS);

   const enum agx_chip chip = dev->dev.chip;
   const bool expect_tile = hk_local_read_tilebuffer(chip);

   for (unsigned suspending = 0; suspending < 2; ++suspending) {
      VkCommandBuffer cb = VK_NULL_HANDLE;
      struct hk_cmd_buffer *cmd = begin_commands(&cb);

      VkRenderingAttachmentInfo atts[COLORS + 1];
      for (unsigned i = 0; i < COLORS; ++i) {
         atts[i] = (VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = colors[i].view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
      }
      atts[COLORS] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = depth.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
                  (suspending ? VK_RENDERING_SUSPENDING_BIT : 0),
         .renderArea.extent = {SIZE, SIZE},
         .layerCount = 1,
         .colorAttachmentCount = COLORS,
         .pColorAttachments = atts,
         .pDepthAttachment = &atts[COLORS],
      };

      PROC(CmdBeginRendering)(cb, &info);
      PROC(CmdExecuteCommands)(cb, 1, &sec);
      const bool kept_lr = cmd->state.gfx.render.kept_local_read_barrier;
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));

      unsigned vdms = 0;
      unsigned total_draws = 0;
      list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
         if (cs->type == HK_CS_VDM) {
            vdms++;
            total_draws += cs->stats.cmds;
         }
      }

      const bool want_kept = expect_tile && !suspending;
      const unsigned want_vdms = want_kept ? 1u : 2u;
      const bool ok = kept_lr == want_kept && vdms == want_vdms &&
                      total_draws == 2u;
      printf("%s 1x %-44s secondary%s: kept_lr=%u vdms=%u draws=%u%s\n",
             agx_chip_name(chip), t.name, suspending ? " (suspending)" : "",
             kept_lr, vdms, total_draws, ok ? "" : "   WRONG");
      failures += !ok;

      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   PROC(FreeCommandBuffers)(device, pool, 1, &sec);
   PROC(DestroyPipeline)(device, pipe_read, NULL);
   PROC(DestroyPipeline)(device, pipe_write, NULL);
   for (unsigned i = 0; i < COLORS; ++i)
      destroy_target(&colors[i]);
   destroy_target(&depth);
}

static void
create_indirect_buffer(void)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = sizeof(struct indirect),
      .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
   };
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &indirect_buffer) ==
         VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, indirect_buffer, &req);
   indirect_memory = allocate(&req, ffs(req.memoryTypeBits) - 1);
   CHECK(PROC(BindBufferMemory)(device, indirect_buffer, indirect_memory, 0) ==
         VK_SUCCESS);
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
   VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR local_read = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
      .dynamicRenderingLocalRead = VK_TRUE,
   };
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT dynamic_state = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
      .pNext = &local_read,
      .extendedDynamicState3LineStippleEnable = VK_TRUE,
   };
   VkPhysicalDeviceLineRasterizationFeaturesEXT lines = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT,
      .pNext = &dynamic_state,
      .bresenhamLines = VK_TRUE,
      .stippledBresenhamLines = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &lines,
      .drawIndirectCount = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f12,
      .dynamicRendering = VK_TRUE,
   };
   const char *const extensions[] = {
      VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME,
      VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
      VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .pEnabledFeatures =
         &(VkPhysicalDeviceFeatures){
            .independentBlend = VK_TRUE,
            .sampleRateShading = VK_TRUE,
         },
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);
   create_indirect_buffer();

   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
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
   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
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

   for (unsigned samples = 1; samples <= 4; samples *= 4) {
      for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
         context = tests[i].name;
         check(&tests[i], samples);
      }
   }
   context = "secondary local read";
   check_secondary_cb_local_read();

   context = "teardown";
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyBuffer)(device, indirect_buffer, NULL);
   PROC(FreeMemory)(device, indirect_memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
