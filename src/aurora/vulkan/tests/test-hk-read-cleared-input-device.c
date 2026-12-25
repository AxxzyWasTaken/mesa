/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A draw that reads, as an input attachment, what the pass cleared at its start
 * (run under the no-op DRM shim, one run per chip).
 *
 * Load operations come before every access of the pass, so such a draw needs no
 * barrier. The clear is only in tile memory until a stream stores it. If the
 * shader reads the attachment from the tile, that is fine. If it reads it as a
 * texture, the pass has to be split first, or the draw gets what was in memory
 * before the pass.
 *
 * The same split is needed after a barrier that the driver kept in the pass
 * because a shader could have read the attachment from the tile.
 *
 * Record such passes through the API, with direct, indirect and indirect count
 * draws. Check that the commands record without an error, that the pass is
 * split exactly if it has to be, and only once, and that the first stream then
 * stores the clear, also in tiles without geometry, or that the driver fills
 * every cleared image instead. Nothing is submitted.
 */
#include "agx_tilebuffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_read_cleared_input_shaders.h"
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

#define SIZE       256
#define MAX_COLORS 3
#define MAX_DRAWS  8

/* The shader reads the second input attachment. That is the second color, or
 * the depth or the stencil. The first one is the first color. */
static const struct test {
   const char *name;
   unsigned colors;
   /* The attachments that the pass clears, the others are loaded. */
   uint8_t cleared_colors;
   bool cleared_depth, cleared_stencil;
   bool reads_depth, reads_stencil;
   /* The shader also writes the depth. No program does that and reads an
    * attachment from the tile. */
   bool writes_depth;
   /* The pass doesn't store what the shader reads. */
   bool unstored;
   /* vkCmdBeginRendering instead of a render pass object. */
   bool dynamic;
   /* A draw before the one that reads, which only writes colors. */
   bool drawn_before;
   /* Barriers between them, one for each of these writes. */
   VkAccessFlags barriers;
   /* The render pass lists what the shader reads as the third input attachment,
    * too. */
   bool listed_twice;
   /* The second color is no color attachment, as in a pass that reads what an
    * earlier one drew. */
   bool input_only;
   /* The first color isn't listed as an input attachment. */
   bool first_unlisted;
   /* The depth is in an image that also has a stencil. */
   bool with_stencil;
   /* Whether the shader reads something that the pass cleared. */
   bool reads_clear;
} tests[] = {
   {"cleared color", 2, 0x2, .reads_clear = true},
   {"loaded color, barrier, no draw before", 2, 0, .writes_depth = true,
    .barriers = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT},
   {"cleared color, not stored", 2, 0x2, .unstored = true,
    .reads_clear = true},
   {"cleared color, dynamic rendering", 2, 0x2, .dynamic = true,
    .reads_clear = true},
   {"loaded color", 2, 0},
   /* On an A18 Pro at 4x, the loaded color keeps one of them out of the tile. */
   {"cleared color, one of three", 3, 0x6, .unstored = true,
    .reads_clear = true},
   {"cleared color, one of three, drawn before", 3, 0x6, .unstored = true,
    .drawn_before = true, .reads_clear = true},
   {"cleared color, writes depth", 2, 0x2, .writes_depth = true,
    .reads_clear = true},
   {"cleared color, writes depth, not stored", 2, 0x2, .writes_depth = true,
    .unstored = true, .reads_clear = true},
   {"cleared color, writes depth, drawn before", 2, 0x2, .writes_depth = true,
    .drawn_before = true, .reads_clear = true},
   {"cleared color, writes depth, dynamic rendering", 2, 0x2,
    .writes_depth = true, .dynamic = true, .reads_clear = true},
   {"loaded color, writes depth", 2, 0, .writes_depth = true},
   /* The third color isn't an input attachment. */
   {"another cleared color, writes depth", 3, 0x4, .writes_depth = true},
   {"cleared depth", 1, 0, .cleared_depth = true, .reads_depth = true,
    .reads_clear = true},
   {"cleared depth, not stored", 1, 0, .cleared_depth = true,
    .reads_depth = true, .unstored = true, .reads_clear = true},
   {"loaded depth", 1, 0, .reads_depth = true},
   {"cleared depth of both, not stored", 1, 0, .cleared_depth = true,
    .reads_depth = true, .unstored = true, .with_stencil = true,
    .reads_clear = true},
   {"cleared depth of both, not stored, drawn before", 1, 0,
    .cleared_depth = true, .reads_depth = true, .unstored = true,
    .drawn_before = true, .with_stencil = true, .reads_clear = true},
   {"cleared depth and stencil, not stored", 1, 0, .cleared_depth = true,
    .cleared_stencil = true, .reads_depth = true, .unstored = true,
    .with_stencil = true, .reads_clear = true},
   /* No draw tests or writes what the shader reads. */
   {"cleared depth, not stored, drawn before", 1, 0, .cleared_depth = true,
    .reads_depth = true, .unstored = true, .drawn_before = true,
    .reads_clear = true},
   {"cleared depth, not stored, after a barrier", 1, 0, .cleared_depth = true,
    .reads_depth = true, .unstored = true, .drawn_before = true,
    .barriers = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    .reads_clear = true},
   /* The barrier for the color stays in the pass, the one for the depth splits
    * it. */
   {"loaded depth, after a barrier for color", 1, 0, .reads_depth = true,
    .drawn_before = true, .barriers = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT},
   {"loaded depth, after barriers for both", 1, 0, .reads_depth = true,
    .drawn_before = true,
    .barriers = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT},
   {"loaded color, writes depth, after a barrier", 2, 0, .writes_depth = true,
    .drawn_before = true, .barriers = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT},
   {"cleared depth, not stored, and color", 1, 0x1, .cleared_depth = true,
    .reads_depth = true, .unstored = true, .reads_clear = true},
   /* The draws test and write the depth. */
   {"cleared stencil", 1, 0, .cleared_stencil = true, .reads_stencil = true,
    .drawn_before = true, .reads_clear = true},
   {"cleared stencil, not stored", 1, 0, .cleared_stencil = true,
    .reads_stencil = true, .unstored = true, .reads_clear = true},
   {"cleared stencil, not stored, drawn before", 1, 0, .cleared_stencil = true,
    .reads_stencil = true, .unstored = true, .drawn_before = true,
    .reads_clear = true},
   {"loaded stencil", 1, 0, .reads_stencil = true, .drawn_before = true},
   {"cleared color, listed twice", 2, 0x2, .listed_twice = true,
    .drawn_before = true, .reads_clear = true},
   {"cleared color, listed twice, writes depth", 2, 0x2, .writes_depth = true,
    .listed_twice = true, .drawn_before = true, .reads_clear = true},
   {"cleared depth, listed twice, not stored", 1, 0, .cleared_depth = true,
    .reads_depth = true, .unstored = true, .listed_twice = true,
    .drawn_before = true, .reads_clear = true},
   /* Clears that the shader can't read don't split the pass. */
   {"loaded color, listed twice, writes depth", 3, 0x4, .writes_depth = true,
    .listed_twice = true, .drawn_before = true},
   {"another pass's color, writes depth", 2, 0x1, .cleared_depth = true,
    .writes_depth = true, .input_only = true, .first_unlisted = true,
    .drawn_before = true},
   {"another pass's color, own one cleared", 2, 0x1, .input_only = true,
    .drawn_before = true},
   {"loaded color, another input cleared, writes depth", 2, 0x1,
    .writes_depth = true},
   {"loaded color, cleared depth, dynamic, writes depth", 2, 0,
    .cleared_depth = true, .writes_depth = true, .dynamic = true},
   {"another pass's color, own one cleared, writes depth", 2, 0x1,
    .writes_depth = true, .input_only = true, .drawn_before = true},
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

static struct target colors[MAX_COLORS], depth;
static VkBuffer indirect_buffer;
static VkDeviceMemory indirect_memory;
static VkCommandPool pool;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout layout;
static VkDescriptorSet set;

#define COLOR_FORMAT VK_FORMAT_R8G8B8A8_UNORM

static VkFormat
depth_format(const struct test *t)
{
   return t->reads_stencil || t->with_stencil ? VK_FORMAT_D32_SFLOAT_S8_UINT
                                              : VK_FORMAT_D32_SFLOAT;
}

static unsigned
color_attachments(const struct test *t)
{
   return t->input_only ? t->colors - 1 : t->colors;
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

static VkAttachmentLoadOp
load_op(bool cleared)
{
   return cleared ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
}

static VkAttachmentStoreOp
store_op(const struct test *t, bool read)
{
   return t->unstored && read ? VK_ATTACHMENT_STORE_OP_DONT_CARE
                              : VK_ATTACHMENT_STORE_OP_STORE;
}

/* One subpass whose input attachments are attachments of the pass too. */
static VkRenderPass
create_render_pass(const struct test *t, VkSampleCountFlagBits samples)
{
   VkAttachmentDescription atts[MAX_COLORS + 1];
   VkAttachmentReference color_refs[MAX_COLORS] = {0};
   for (unsigned i = 0; i < t->colors; ++i) {
      atts[i] = (VkAttachmentDescription){
         .format = COLOR_FORMAT,
         .samples = samples,
         .loadOp = load_op(t->cleared_colors & BITFIELD_BIT(i)),
         .storeOp = store_op(t, i == 1),
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
         .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      color_refs[i] = (VkAttachmentReference){i, VK_IMAGE_LAYOUT_GENERAL};
   }
   atts[t->colors] = (VkAttachmentDescription){
      .format = depth_format(t),
      .samples = samples,
      .loadOp = load_op(t->cleared_depth),
      .storeOp = store_op(t, t->reads_depth),
      .stencilLoadOp = load_op(t->cleared_stencil),
      .stencilStoreOp = store_op(t, t->reads_stencil),
      .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
      .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkAttachmentReference depth_ref = {t->colors, VK_IMAGE_LAYOUT_GENERAL};
   const VkAttachmentReference unused = {VK_ATTACHMENT_UNUSED,
                                         VK_IMAGE_LAYOUT_UNDEFINED};
   const VkAttachmentReference read =
      t->reads_depth || t->reads_stencil ? depth_ref : color_refs[1];
   const VkAttachmentReference inputs[] = {
      t->first_unlisted ? unused : color_refs[0],
      read,
      read,
   };
   const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .inputAttachmentCount = t->listed_twice ? 3 : 2,
      .pInputAttachments = inputs,
      .colorAttachmentCount = color_attachments(t),
      .pColorAttachments = color_refs,
      .pDepthStencilAttachment = &depth_ref,
   };
   const VkRenderPassCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = t->colors + 1,
      .pAttachments = atts,
      .subpassCount = 1,
      .pSubpasses = &subpass,
   };
   VkRenderPass pass;
   CHECK(PROC(CreateRenderPass)(device, &info, NULL, &pass) == VK_SUCCESS);
   return pass;
}

/* reads: the pipeline that reads the input attachment, or one that only writes
 * colors. */
static VkPipeline
create_pipeline(const struct test *t, bool reads, VkSampleCountFlagBits samples,
                VkRenderPass pass)
{
#define CODE(name) {sizeof(name), name}
   static const struct code {
      size_t size;
      const uint32_t *words;
   } vertex = CODE(hk_read_cleared_input_vert),
     draw = CODE(hk_read_cleared_input_draw),
     fragment[2][3] = {
        {CODE(hk_read_cleared_input_frag), CODE(hk_read_cleared_input_frag_depth),
         CODE(hk_read_cleared_input_frag_stencil)},
        {CODE(hk_read_cleared_input_frag_ms),
         CODE(hk_read_cleared_input_frag_ms_depth),
         CODE(hk_read_cleared_input_frag_ms_stencil)},
     };
   const unsigned kind = t->reads_stencil ? 2 : t->writes_depth;
   const struct code *const code[] = {
      &vertex, reads ? &fragment[samples > 1][kind] : &draw};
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
   /* The earlier draw doesn't cover the pass, or it could run as a dispatch. */
   const VkRect2D scissor = {.extent = {SIZE, reads ? SIZE : SIZE / 2}};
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
   /* What is read isn't written: that would need a barrier. */
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = reads && !t->reads_depth,
      .depthWriteEnable = reads && !t->reads_depth,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
   };
   const VkPipelineColorBlendAttachmentState blend[MAX_COLORS] = {
      {.colorWriteMask = 0xf},
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = color_attachments(t),
      .pAttachments = blend,
   };
   const VkFormat formats[MAX_COLORS] = {COLOR_FORMAT, COLOR_FORMAT,
                                         COLOR_FORMAT};
   const VkDynamicState stipple = VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT;
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &stipple,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = t->colors,
      .pColorAttachmentFormats = formats,
      .depthAttachmentFormat = depth_format(t),
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = t->dynamic ? &rendering : NULL,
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
      .renderPass = t->dynamic ? VK_NULL_HANDLE : pass,
   };
   VkPipeline pipeline;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &pipeline) == VK_SUCCESS);
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      PROC(DestroyShaderModule)(device, stages[i].module, NULL);
   return pipeline;
}

/* Whether a stream is still part of the command buffer. */
static struct hk_cs *
last_cdm(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *last = NULL;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM)
         last = cs;
   }
   return last;
}

/* Whether a VDM stream's vertex (ta) or fragment half waits on target_cdm,
 * either directly on the CDM subqueue or transitively through an earlier VDM
 * stream that itself waits on target_cdm. */
static bool
vdm_waits_on_cdm(const struct hk_cs *vdm, const struct hk_cs *target_cdm,
                 bool ta)
{
   const struct hk_sync_dep *d = ta ? vdm->sync.dep_ta : vdm->sync.dep;
   if (d[HK_SYNC_CDM].cut && d[HK_SYNC_CDM].cut->sync.seq >= target_cdm->sync.seq)
      return true;
   const struct hk_cs *prev_vdm = d[HK_SYNC_VDM].cut;
   while (prev_vdm) {
      if (prev_vdm->sync.dep[HK_SYNC_CDM].cut &&
          prev_vdm->sync.dep[HK_SYNC_CDM].cut->sync.seq >= target_cdm->sync.seq)
         return true;
      if (prev_vdm->sync.dep_ta[HK_SYNC_CDM].cut &&
          prev_vdm->sync.dep_ta[HK_SYNC_CDM].cut->sync.seq >=
             target_cdm->sync.seq)
         return true;
      prev_vdm = prev_vdm->sync.dep[HK_SYNC_VDM].cut;
   }
   return false;
}

static bool
recorded(struct hk_cmd_buffer *cmd, const struct hk_cs *stream)
{
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs == stream)
         return true;
   }
   return false;
}

/* The number of dispatches in the command buffer. */
static unsigned
count_dispatches(struct hk_cmd_buffer *cmd)
{
   unsigned count = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM)
         count += cs->stats.cmds;
   }
   return count;
}

/* Whether the first stream of a split pass stores what the shader reads, and
 * the clear also in tiles without geometry. drawn: draws made the clears. */
static bool
stores_clear(const struct test *t, const struct hk_cs *first, bool drawn)
{
   agx_unpack(NULL, &first->cr.zls_control, ZLS_CONTROL, zls);
   return (drawn || first->cr.process_empty_tiles) &&
          (!t->reads_depth || zls.z_store) &&
          (!t->reads_stencil || zls.s_store) &&
          first->cr.eot.main.usc == first->cr.eot.partial.usc;
}

static void
begin(VkCommandBuffer cb, const struct test *t, VkRenderPass pass,
      VkFramebuffer framebuffer)
{
   if (!t->dynamic) {
      const VkClearValue clear[MAX_COLORS + 1] = {0};
      const VkRenderPassBeginInfo info = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = pass,
         .framebuffer = framebuffer,
         .renderArea.extent = {SIZE, SIZE},
         .clearValueCount = t->colors + 1,
         .pClearValues = clear,
      };
      PROC(CmdBeginRenderPass)(cb, &info, VK_SUBPASS_CONTENTS_INLINE);
      return;
   }
   VkRenderingAttachmentInfo atts[MAX_COLORS + 1];
   for (unsigned i = 0; i <= t->colors; ++i) {
      const bool z = i == t->colors;
      atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = z ? depth.view : colors[i].view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = load_op(z ? t->cleared_depth
                             : t->cleared_colors & BITFIELD_BIT(i)),
         .storeOp = store_op(t, z ? t->reads_depth : i == 1),
      };
   }
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = t->colors,
      .pColorAttachments = atts,
      .pDepthAttachment = &atts[t->colors],
   };
   PROC(CmdBeginRendering)(cb, &info);
}

static void
record_barriers(VkCommandBuffer cb, const struct test *t)
{
   u_foreach_bit(i, t->barriers) {
      const VkMemoryBarrier barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = BITFIELD_BIT(i),
         .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
      };
      PROC(CmdPipelineBarrier)(
         cb,
         barrier.srcAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
            ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
            : VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_DEPENDENCY_BY_REGION_BIT, 1,
         &barrier, 0, NULL, 0, NULL);
   }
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

/* The same pass in a command buffer once for every kind of draw. Only the first
 * one binds something, unless each has a draw before the one that reads. */
static void
check_passes(const struct test *t, VkSampleCountFlagBits samples)
{
   const enum agx_chip chip = dev->dev.chip;
   for (unsigned i = 0; i < MAX_COLORS; ++i)
      colors[i] = create_target(COLOR_FORMAT, samples);
   depth = create_target(depth_format(t), samples);
   /* A view for a shader has only one of the aspects. */
   VkImageView aspect = VK_NULL_HANDLE;
   if (t->reads_stencil || t->with_stencil) {
      const VkImageViewCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = depth.image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = depth_format(t),
         .subresourceRange = {t->reads_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT
                                               : VK_IMAGE_ASPECT_DEPTH_BIT,
                              0, 1, 0, 1},
      };
      CHECK(PROC(CreateImageView)(device, &info, NULL, &aspect) == VK_SUCCESS);
   }
   const VkDescriptorImageInfo input = {
      .imageView = aspect           ? aspect
                   : t->reads_depth ? depth.view
                                    : colors[1].view,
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

   const VkRenderPass pass = create_render_pass(t, samples);
   VkImageView views[MAX_COLORS + 1];
   for (unsigned i = 0; i < t->colors; ++i)
      views[i] = colors[i].view;
   views[t->colors] = depth.view;
   const VkFramebufferCreateInfo framebuffer_info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = pass,
      .attachmentCount = t->colors + 1,
      .pAttachments = views,
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
   };
   VkFramebuffer framebuffer;
   CHECK(PROC(CreateFramebuffer)(device, &framebuffer_info, NULL,
                                 &framebuffer) == VK_SUCCESS);
   const VkPipeline pipeline = create_pipeline(t, true, samples, pass);
   const VkPipeline plain = create_pipeline(t, false, samples, pass);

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

   for (unsigned kind = 0; kind < ARRAY_SIZE(draw_names); ++kind) {
      const unsigned dispatches = count_dispatches(cmd);
      begin(cb, t, pass, framebuffer);
      CHECK(cmd->current_cs.gfx && cmd->current_cs.gfx->g17p_pass_begins);
      struct hk_cs *const first = cmd->current_cs.gfx;
      const bool drawn_clears = first->stats.cmds != 0;
      const bool spills =
         agx_tilebuffer_spills(&cmd->state.gfx.render.tilebuffer);
      if (t->colors == 3 && !(t->cleared_colors & 1) && samples > 1 &&
          agx_chip_uncovered_tile_ms_reload_defect(
             chip, dev->dev.params.chip_id, samples))
         CHECK(spills);
      PROC(CmdSetLineStippleEnableEXT)(cb, false);
      if (t->drawn_before) {
         const unsigned draws = first->stats.cmds;
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, plain);
         PROC(CmdDraw)(cb, 3, 1, 0, 0);
         CHECK(cmd->current_cs.gfx == first && first->stats.cmds > draws);
      }
      record_barriers(cb, t);
      if (kind == 0 || t->drawn_before) {
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     layout, 0, 1, &set, 0, NULL);
      }
      PROC(CmdSetLineStippleEnableEXT)(cb, kind == 3);

      struct hk_cs *cs[2] = {0};
      bool tile = false;
      struct hk_cs *cdm_before_first = last_cdm(cmd);
      bool waits_ta = true, waits_frag = true;
      bool count_used_slow_predicate = false;
      for (unsigned i = 0; i < ARRAY_SIZE(cs); ++i) {
         const uint32_t cpu_calls_before = cmd->state.indirect_cpu.calls;
         record_draw(cb, kind);
         if (vk_command_buffer_has_error(&cmd->vk)) {
            printf("%s %ux %-46s %-20s doesn't record   WRONG\n",
                   agx_chip_name(chip), samples, t->name, draw_names[kind]);
            failures++;
            goto out;
         }
         const struct hk_linked_shader *linked =
            cmd->state.gfx.linked[MESA_SHADER_FRAGMENT];
         CHECK(linked && cmd->current_cs.gfx);
         CHECK(!i || linked->uses_local_read_tile == tile);
         tile = linked->uses_local_read_tile;
         cs[i] = cmd->current_cs.gfx;
         if (kind == 2 && cmd->state.indirect_cpu.calls > cpu_calls_before &&
             cmd->state.gfx.dirty == 0)
            count_used_slow_predicate = true;
         if (i == 0) {
            struct hk_cs *first_draw_cdm = last_cdm(cmd);
            if (first_draw_cdm && first_draw_cdm != cdm_before_first) {
               waits_ta = vdm_waits_on_cdm(cs[0], first_draw_cdm, true);
               waits_frag = vdm_waits_on_cdm(cs[0], first_draw_cdm, false);
            }
         }
      }
      CHECK(!(tile && (t->writes_depth || t->reads_depth || t->reads_stencil)));

      const bool split = !cs[0]->g17p_pass_begins;
      if (t->dynamic)
         PROC(CmdEndRendering)(cb);
      else
         PROC(CmdEndRenderPass)(cb);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));

      /* A first stream without draws can become a fill of the images. The next
       * one can then use the same memory. */
      const bool filled = split && (cs[0] == first || !recorded(cmd, first));
      /* The fill of an image is one dispatch. An indirect draw can need others.
       */
      const unsigned fills = count_dispatches(cmd) - dispatches;
      const unsigned clears = util_bitcount(t->cleared_colors) +
                              t->cleared_depth + t->cleared_stencil;
      const bool stored =
         !split || !t->reads_clear ||
         (filled ? !t->drawn_before && !drawn_clears &&
                      (kind == 0 ? fills == clears : fills >= clears)
                 : stores_clear(t, first, drawn_clears));

      /* A non-splitting, non-stippled count draw on a chip with VDM stream
       * links must stay on the GPU builder or VDM-truncate fast path instead
       * of falling back to the O(maxDrawCount) predicate kernel. */
      const bool count_fast =
         kind != 2 || split || !agx_chip_vdm_stream_link_supported(chip) ||
         !count_used_slow_predicate;
      const bool ok = split == ((t->reads_clear || t->barriers) && !tile) &&
                      stored && cs[1] == cs[0] && waits_ta && waits_frag &&
                      count_fast;
      printf("%s %ux %-46s %-20s reads %s: %s%s%s%s%s%s\n", agx_chip_name(chip),
             samples, t->name, draw_names[kind],
             tile ? "the tile" : "memory  ",
             !split   ? "one piece"
             : filled ? "split, filled"
                      : "split",
             stored ? "" : ", clear not stored",
             cs[1] == cs[0] ? "" : ", split again",
             (waits_ta && waits_frag) ? "" : ", misses pre-gfx wait",
             count_fast ? "" : ", slow count fallback",
             ok ? "" : "   WRONG");
      failures += !ok;
   }

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
out:
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   PROC(DestroyPipeline)(device, pipeline, NULL);
   PROC(DestroyPipeline)(device, plain, NULL);
   PROC(DestroyFramebuffer)(device, framebuffer, NULL);
   PROC(DestroyRenderPass)(device, pass, NULL);
   for (unsigned i = 0; i < MAX_COLORS; ++i)
      destroy_target(&colors[i]);
   PROC(DestroyImageView)(device, aspect, NULL);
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
   VkPhysicalDeviceShaderObjectFeaturesEXT shader_object = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .shaderObject = VK_TRUE,
   };
   VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR local_read = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
      .pNext = &shader_object,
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
      VK_EXT_SHADER_OBJECT_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .pEnabledFeatures =
         &(VkPhysicalDeviceFeatures){.sampleRateShading = VK_TRUE},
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

   /* Verify input_attachment_mask is preserved even when local_read_nir is
    * dropped (depth-writing FS) and survives binary serialization/reload. */
   {
      context = "shader binary input_attachment_mask round-trip";
      const VkShaderCreateInfoEXT spv_info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
         .codeSize = sizeof(hk_read_cleared_input_frag_depth),
         .pCode = hk_read_cleared_input_frag_depth,
         .pName = "main",
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
      };
      VkShaderEXT spv_shader = VK_NULL_HANDLE;
      CHECK(PROC(CreateShadersEXT)(device, 1, &spv_info, NULL, &spv_shader) ==
            VK_SUCCESS);
      const struct hk_api_shader *s0 =
         container_of(vk_shader_from_handle(spv_shader), struct hk_api_shader,
                      vk);
      CHECK(s0->variants[0].info.fs.has_input_attachments);
      CHECK(s0->variants[0].info.fs.input_attachment_mask == BITFIELD_BIT(1));
      CHECK(s0->variants[0].local_read_nir == NULL);

      size_t bin_size = 0;
      CHECK(PROC(GetShaderBinaryDataEXT)(device, spv_shader, &bin_size, NULL) ==
            VK_SUCCESS);
      CHECK(bin_size > 0);
      void *bin = malloc(bin_size);
      CHECK(bin != NULL);
      CHECK(PROC(GetShaderBinaryDataEXT)(device, spv_shader, &bin_size, bin) ==
            VK_SUCCESS);

      const VkShaderCreateInfoEXT bin_info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .codeType = VK_SHADER_CODE_TYPE_BINARY_EXT,
         .codeSize = bin_size,
         .pCode = bin,
         .pName = "main",
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
      };
      VkShaderEXT bin_shader = VK_NULL_HANDLE;
      CHECK(PROC(CreateShadersEXT)(device, 1, &bin_info, NULL, &bin_shader) ==
            VK_SUCCESS);
      const struct hk_api_shader *s1 =
         container_of(vk_shader_from_handle(bin_shader), struct hk_api_shader,
                      vk);
      CHECK(s1->variants[0].info.fs.has_input_attachments);
      CHECK(s1->variants[0].info.fs.input_attachment_mask == BITFIELD_BIT(1));
      CHECK(s1->variants[0].local_read_nir == NULL);

      PROC(DestroyShaderEXT)(device, bin_shader, NULL);
      PROC(DestroyShaderEXT)(device, spv_shader, NULL);
      free(bin);
   }

   for (unsigned samples = 1; samples <= 4; samples *= 4) {
      for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
         context = tests[i].name;
         check_passes(&tests[i], samples);
      }
   }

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
