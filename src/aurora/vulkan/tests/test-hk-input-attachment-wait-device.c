/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A render pass object that has what an earlier one drew only as an input
 * attachment (run under the no-op DRM shim, one run per chip).
 *
 * The load operation of an input attachment is an attachment access, and it
 * comes before every read of the pass. So a dependency from attachment writes
 * to attachment reads is enough for the application (Render Pass Load
 * Operations: "external synchronization with attachment access only needs to
 * synchronize the load operations with previous commands"). The driver defers
 * the wait of such a dependency to the passes whose attachments overlap, and
 * vkCmdBeginRendering() doesn't get the input attachment.
 *
 * Likewise the store operation comes after every read of the pass. So a later
 * pass that writes the attachment needs only a dependency between attachment
 * accesses too.
 *
 * The driver may also leave the clear of a pass without draws to the next pass
 * that loads the image. The clear then comes too late for a pass in between
 * that only reads the image.
 *
 * Record such passes through the API: one that writes, one that reads and one
 * that writes again. If a draw reads the input attachment, check that what the
 * first pass recorded is still there, and that each stream waits for the one
 * before it, whatever kind of dependency there is.
 *
 * The driver may run a pass of one plain triangle as a dispatch. Record the
 * passes that write in both ways, and a first pass that only clears.
 *
 * With multiview, an attachment is cleared per view, at the first use of each
 * view. So a subpass can have an attachment only as an input attachment and
 * still be the first one that uses a view of it. The runtime records the clear
 * of that view as a render of its own, right before the one of the subpass. The
 * application can't order the two, because both belong to one subpass. Check
 * that the stream that reads waits for that clear.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_read_cleared_input_shaders.h"
#include "hk_render_stores_shaders.h"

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

/* What the first pass writes and the second one has as an input attachment. */
enum aspect { COLOR, DEPTH, ASPECTS };

static const struct {
   const char *name;
   VkFormat format;
   VkImageAspectFlags aspect;
   VkImageUsageFlags usage;
   VkPipelineStageFlags write_stage, load_stage;
   VkAccessFlags write, load;
} aspects[ASPECTS] = {
   [COLOR] = {"color", VK_FORMAT_R32_UINT, VK_IMAGE_ASPECT_COLOR_BIT,
              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
              VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
              VK_ACCESS_COLOR_ATTACHMENT_READ_BIT},
   [DEPTH] = {"depth", VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT,
              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
              VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
              VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT},
};

/* Where the dependency is: in the second render pass, or a barrier between
 * both. */
enum how { SUBPASS, MEMORY, IMAGE, HOWS };
static const char *const hows[HOWS] = {"subpass dependency", "memory barrier",
                                       "image barrier"};

/* What a dependency makes the writes before it visible to: the load operation,
 * the reads of the fragment shader, or the writes of a later pass. */
enum to { TO_LOAD, TO_READ, TO_WRITE };
static const char *const tos[] = {"to the load", "to the read"};

/* What the second pass does with the input attachment. */
enum second { NOT_IN_PASS, READS, READS_AFTER_PLAIN, SECONDS };
static const char *const seconds[SECONDS] = {
   "not in the pass", "read by the first draw", "read by the second draw"};

/* How the first and the last pass write: with a draw that is always a render,
 * or with one plain triangle, which the driver may run as a dispatch. Or the
 * first one only clears. */
enum writer { RENDERS, PLAIN_TRIANGLES, ONLY_CLEARS, WRITERS };
static const char *const writers[WRITERS] = {"render", "plain triangle",
                                             "clear only"};

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static VkCommandPool pool;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout layout;
static VkDescriptorSet set;

static struct target
create_target_views(VkFormat format, VkImageAspectFlags aspect,
                    VkImageUsageFlags usage, unsigned layers,
                    VkSampleCountFlagBits samples)
{
   struct target t;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = layers,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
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
      .viewType =
         layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspect, 0, 1, 0, layers},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &t.view) == VK_SUCCESS);
   return t;
}

static struct target
create_target(VkFormat format, VkImageAspectFlags aspect,
              VkImageUsageFlags usage)
{
   return create_target_views(format, aspect, usage, 1, VK_SAMPLE_COUNT_1_BIT);
}

static void
destroy_target(struct target *t)
{
   PROC(DestroyImageView)(device, t->view, NULL);
   PROC(DestroyImage)(device, t->image, NULL);
   PROC(FreeMemory)(device, t->memory, NULL);
}

static VkAttachmentDescription
attachment(VkFormat format)
{
   return (VkAttachmentDescription){
      .format = format,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      /* One layout throughout: no transition adds a wait. */
      .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
      .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
}

/* The pass that writes what the other one reads. It is also the one that writes
 * it again afterwards. */
static VkRenderPass
create_writing_pass(enum aspect a, bool clears, bool dependency)
{
   VkAttachmentDescription att = attachment(aspects[a].format);
   if (clears)
      att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   const VkAttachmentReference ref = {0, VK_IMAGE_LAYOUT_GENERAL};
   const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = a == COLOR,
      .pColorAttachments = a == COLOR ? &ref : NULL,
      .pDepthStencilAttachment = a == DEPTH ? &ref : NULL,
   };
   const VkSubpassDependency dep = {
      .srcSubpass = VK_SUBPASS_EXTERNAL,
      .srcStageMask = aspects[a].write_stage,
      .dstStageMask = aspects[a].write_stage,
      .srcAccessMask = aspects[a].write,
      .dstAccessMask = aspects[a].load | aspects[a].write,
   };
   const VkRenderPassCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &att,
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = dependency,
      .pDependencies = &dep,
   };
   VkRenderPass pass;
   CHECK(PROC(CreateRenderPass)(device, &info, NULL, &pass) == VK_SUCCESS);
   return pass;
}

static void
dependency(enum aspect a, enum to to, VkPipelineStageFlags *stage,
           VkAccessFlags *access)
{
   *stage = aspects[a].load_stage;
   *access = aspects[a].load;
   if (to == TO_READ) {
      *stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
      *access = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
   } else if (to == TO_WRITE) {
      *stage = aspects[a].write_stage;
      *access |= aspects[a].write;
   }
}

/* The pass that has it only as an input attachment, or not at all. */
static VkRenderPass
create_second_pass(enum aspect a, enum how how, enum to to, bool input)
{
   const VkAttachmentDescription atts[] = {attachment(VK_FORMAT_R8G8B8A8_UNORM),
                                           attachment(aspects[a].format)};
   const VkAttachmentReference color = {0, VK_IMAGE_LAYOUT_GENERAL};
   const VkAttachmentReference inputs[] = {
      {VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED},
      {1, VK_IMAGE_LAYOUT_GENERAL},
   };
   const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .inputAttachmentCount = input ? ARRAY_SIZE(inputs) : 0,
      .pInputAttachments = inputs,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
   };
   VkSubpassDependency dep = {
      .srcSubpass = VK_SUBPASS_EXTERNAL,
      .srcStageMask = aspects[a].write_stage,
      .srcAccessMask = aspects[a].write,
   };
   dependency(a, to, &dep.dstStageMask, &dep.dstAccessMask);
   const VkRenderPassCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = input ? 2 : 1,
      .pAttachments = atts,
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = how == SUBPASS,
      .pDependencies = &dep,
   };
   VkRenderPass pass;
   CHECK(PROC(CreateRenderPass)(device, &info, NULL, &pass) == VK_SUCCESS);
   return pass;
}

static VkFramebuffer
create_framebuffer(VkRenderPass pass, const VkImageView *views, unsigned count)
{
   const VkFramebufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = pass,
      .attachmentCount = count,
      .pAttachments = views,
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(PROC(CreateFramebuffer)(device, &info, NULL, &fb) == VK_SUCCESS);
   return fb;
}

static VkShaderModule
shader_module(const uint32_t *code, size_t size)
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
#define MODULE(name) shader_module(name, sizeof(name))

/* Without a fragment shader if fs is VK_NULL_HANDLE. */
static VkPipeline
create_subpass_pipeline(VkRenderPass pass, uint32_t subpass,
                        VkSampleCountFlagBits samples, VkShaderModule vs,
                        VkShaderModule fs, bool color, bool depth)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs,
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
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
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
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = depth,
      .depthWriteEnable = depth,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
   };
   const VkPipelineColorBlendAttachmentState blend = {
      .colorWriteMask = fs ? 0xf : 0,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = color,
      .pAttachments = &blend,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = fs ? 2 : 1,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .layout = layout,
      .renderPass = pass,
      .subpass = subpass,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
}

static VkPipeline
create_pipeline(VkRenderPass pass, VkShaderModule vs, VkShaderModule fs,
                bool color, bool depth)
{
   return create_subpass_pipeline(pass, 0, VK_SAMPLE_COUNT_1_BIT, vs, fs, color,
                                  depth);
}

static void
begin_pass(VkCommandBuffer cb, VkRenderPass pass, VkFramebuffer fb)
{
   static const VkClearValue clears[2];
   const VkRenderPassBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = pass,
      .framebuffer = fb,
      .renderArea.extent = {SIZE, SIZE},
      .clearValueCount = ARRAY_SIZE(clears),
      .pClearValues = clears,
   };
   PROC(CmdBeginRenderPass)(cb, &info, VK_SUBPASS_CONTENTS_INLINE);
}

static void
draw(VkCommandBuffer cb, VkPipeline pipeline, enum writer writer)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   PROC(CmdDraw)(cb, 3, writer == PLAIN_TRIANGLES ? 1 : 2, 0, 0);
}

static void
barrier(VkCommandBuffer cb, enum aspect a, enum how how, enum to to,
        VkImage image)
{
   VkPipelineStageFlags stage;
   VkAccessFlags access;
   dependency(a, to, &stage, &access);
   const VkMemoryBarrier memory_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = aspects[a].write,
      .dstAccessMask = access,
   };
   const VkImageMemoryBarrier image_barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = aspects[a].write,
      .dstAccessMask = access,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange = {aspects[a].aspect, 0, 1, 0, 1},
   };
   PROC(CmdPipelineBarrier)(cb, aspects[a].write_stage, stage, 0, how == MEMORY,
                            &memory_barrier, 0, NULL, how == IMAGE,
                            &image_barrier);
}

/* The last stream before end in the order of the driver, or the last one of all
 * if end is NULL. */
static const struct hk_cs *
last_stream(const struct hk_cmd_buffer *cmd, const struct hk_cs *end)
{
   const struct hk_cs *last = NULL;
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if ((!end || cs->sync.seq < end->sync.seq) &&
          (!last || cs->sync.seq > last->sync.seq))
         last = cs;
   }
   return last;
}

static unsigned
streams_before(const struct hk_cmd_buffer *cmd, const struct hk_cs *end)
{
   unsigned count = 0;
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node)
      count += cs->sync.seq < end->sync.seq;
   return count;
}

static enum hk_sync_sq
subqueue(const struct hk_cs *cs)
{
   return cs->type == HK_CS_CDM ? HK_SYNC_CDM : HK_SYNC_VDM;
}

static bool
waits(const struct hk_sync_dep dep[HK_SYNC_NUM_SQ], const struct hk_cs *cs)
{
   const struct hk_cs *cut = dep[subqueue(cs)].cut;
   return cut && cut->sync.seq >= cs->sync.seq;
}

/* What part of a stream waits for an earlier one. */
static const char *
waiting(const struct hk_cs *cs, const struct hk_cs *earlier)
{
   if (cs == earlier)
      return "one stream";
   if (cs->type == HK_CS_CDM)
      return waits(cs->sync.dep, earlier) ? "dispatch" : "no wait";
   const bool fragment = waits(cs->sync.dep, earlier);
   const bool vertex = waits(cs->sync.dep_ta, earlier);
   return fragment && vertex ? "both halves"
          : fragment         ? "fragment half"
          : vertex           ? "vertex half"
                             : "no wait";
}

static void
check(enum aspect a, enum how how, enum to to, enum second second,
      enum writer writer)
{
   struct target x =
      create_target(aspects[a].format, aspects[a].aspect,
                    aspects[a].usage | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
   struct target y =
      create_target(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
   const VkDescriptorImageInfo input = {
      .imageView = x.view,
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

   const VkRenderPass passes[] = {
      create_writing_pass(a, writer == ONLY_CLEARS, false),
      create_second_pass(a, how, to, second != NOT_IN_PASS),
      create_writing_pass(a, false, how == SUBPASS)};
   const VkImageView views[] = {y.view, x.view};
   const VkFramebuffer framebuffers[] = {
      create_framebuffer(passes[0], &x.view, 1),
      create_framebuffer(passes[1], views, second != NOT_IN_PASS ? 2 : 1),
      create_framebuffer(passes[2], &x.view, 1)};
   const VkShaderModule vs = MODULE(hk_read_cleared_input_vert);
   const VkShaderModule write_fs = MODULE(hk_render_stores_frag);
   const VkShaderModule read_fs =
      a == COLOR ? MODULE(hk_read_cleared_input_frag_stencil)
                 : MODULE(hk_read_cleared_input_frag);
   const VkPipeline writes =
      create_pipeline(passes[0], vs, write_fs, a == COLOR, a == DEPTH);
   const VkPipeline writes_again =
      create_pipeline(passes[2], vs, write_fs, a == COLOR, a == DEPTH);
   const VkPipeline plain =
      create_pipeline(passes[1], vs, VK_NULL_HANDLE, true, false);
   const VkPipeline reads =
      second == NOT_IN_PASS
         ? VK_NULL_HANDLE
         : create_pipeline(passes[1], vs, read_fs, true, false);

   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);

   begin_pass(cb, passes[0], framebuffers[0]);
   if (writer != ONLY_CLEARS)
      draw(cb, writes, writer);
   PROC(CmdEndRenderPass)(cb);

   if (how != SUBPASS)
      barrier(cb, a, how, to, x.image);

   begin_pass(cb, passes[1], framebuffers[1]);
   if (second != READS)
      draw(cb, plain, RENDERS);
   if (second != NOT_IN_PASS) {
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                  0, 1, &set, 0, NULL);
      draw(cb, reads, RENDERS);
   }
   PROC(CmdEndRenderPass)(cb);
   const struct hk_cs *reader = last_stream(cmd, NULL);
   CHECK(reader && reader->stats.cmds);

   if (how != SUBPASS)
      barrier(cb, a, how, TO_WRITE, x.image);
   begin_pass(cb, passes[2], framebuffers[2]);
   draw(cb, writes_again, writer);
   PROC(CmdEndRenderPass)(cb);
   const struct hk_cs *last = last_stream(cmd, NULL);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   /* Look only now what is left of the first pass: the last one may have taken
    * its clear. */
   const unsigned before = streams_before(cmd, reader);
   const struct hk_cs *source = last_stream(cmd, reader);
   const bool reads_it = second != NOT_IN_PASS;
   const bool lost = reads_it && before != 1;
   const bool wrong_read =
      reads_it && (!source || !waits(reader->sync.dep, source));
   const bool wrong_write =
      reads_it && (last == reader || !waits(last->sync.dep, reader));
   printf("%s %s by a %-14s, %-18s %s, %-23s: %u of 1 before%s, "
          "read %s%s, next write %s%s\n",
          agx_chip_name(dev->dev.chip), aspects[a].name, writers[writer],
          hows[how], tos[to], seconds[second], before, lost ? " WRONG" : "",
          source ? waiting(reader, source) : "nothing",
          wrong_read ? " WRONG" : "", waiting(last, reader),
          wrong_write ? " WRONG" : "");
   failures += lost || wrong_read || wrong_write;

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   PROC(DestroyPipeline)(device, writes, NULL);
   PROC(DestroyPipeline)(device, writes_again, NULL);
   PROC(DestroyPipeline)(device, plain, NULL);
   PROC(DestroyPipeline)(device, reads, NULL);
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyShaderModule)(device, write_fs, NULL);
   PROC(DestroyShaderModule)(device, read_fs, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(passes); ++i) {
      PROC(DestroyFramebuffer)(device, framebuffers[i], NULL);
      PROC(DestroyRenderPass)(device, passes[i], NULL);
   }
   destroy_target(&x);
   destroy_target(&y);
}

/* How the second subpass of a multiview pass uses the image. */
enum use { AS_INPUT, AS_ATTACHMENT, USES };
static const char *const uses[USES] = {"input", "attachment"};

/* The views of both subpasses. */
static const struct {
   uint32_t first, second;
} view_masks[] = {{1, 2}, {1, 3}, {2, 1}, {2, 3}, {3, 2}, {3, 3}};

/* Two subpasses: the first one clears the image and draws, the second one reads
 * it as an input attachment or draws again. */
static VkRenderPass
create_multiview_pass(enum aspect a, enum use use, unsigned v,
                      VkSampleCountFlagBits samples)
{
   VkAttachmentDescription atts[] = {attachment(VK_FORMAT_R8G8B8A8_UNORM),
                                     attachment(aspects[a].format)};
   atts[0].samples = atts[1].samples = samples;
   atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   const VkAttachmentReference color = {0, VK_IMAGE_LAYOUT_GENERAL};
   const VkAttachmentReference x = {1, VK_IMAGE_LAYOUT_GENERAL};
   const VkAttachmentReference inputs[] = {
      {VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED},
      x,
   };
   const VkSubpassDescription draws = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = a == COLOR,
      .pColorAttachments = a == COLOR ? &x : NULL,
      .pDepthStencilAttachment = a == DEPTH ? &x : NULL,
   };
   const VkSubpassDescription subpasses[] = {
      draws,
      use == AS_ATTACHMENT
         ? draws
         : (VkSubpassDescription){
              .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
              .inputAttachmentCount = ARRAY_SIZE(inputs),
              .pInputAttachments = inputs,
              .colorAttachmentCount = 1,
              .pColorAttachments = &color,
           },
   };
   /* All that the application can say: the second subpass waits for the first
    * one. */
   const VkSubpassDependency dep = {
      .srcSubpass = 0,
      .dstSubpass = 1,
      .srcStageMask = aspects[a].write_stage,
      .dstStageMask =
         aspects[a].write_stage | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
      .srcAccessMask = aspects[a].write,
      .dstAccessMask = aspects[a].load | aspects[a].write |
                       VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
   };
   const uint32_t masks[] = {view_masks[v].first, view_masks[v].second};
   const VkRenderPassMultiviewCreateInfo multiview = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO,
      .subpassCount = ARRAY_SIZE(masks),
      .pViewMasks = masks,
   };
   const VkRenderPassCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .pNext = &multiview,
      .attachmentCount = ARRAY_SIZE(atts),
      .pAttachments = atts,
      .subpassCount = ARRAY_SIZE(subpasses),
      .pSubpasses = subpasses,
      .dependencyCount = 1,
      .pDependencies = &dep,
   };
   VkRenderPass pass;
   CHECK(PROC(CreateRenderPass)(device, &info, NULL, &pass) == VK_SUCCESS);
   return pass;
}

static void
check_views(enum aspect a, enum use use, unsigned v,
            VkSampleCountFlagBits samples)
{
   struct target x = create_target_views(
      aspects[a].format, aspects[a].aspect,
      aspects[a].usage | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, 2, samples);
   struct target y =
      create_target_views(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 2, samples);
   const VkDescriptorImageInfo input = {
      .imageView = x.view,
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

   const VkRenderPass pass = create_multiview_pass(a, use, v, samples);
   const VkImageView targets[] = {y.view, x.view};
   const VkFramebuffer fb =
      create_framebuffer(pass, targets, ARRAY_SIZE(targets));
   const bool ms = samples != VK_SAMPLE_COUNT_1_BIT;
   const VkShaderModule vs = MODULE(hk_read_cleared_input_vert);
   const VkShaderModule write_fs = MODULE(hk_render_stores_frag);
   const VkShaderModule read_fs =
      a == COLOR ? (ms ? MODULE(hk_read_cleared_input_frag_ms_stencil)
                       : MODULE(hk_read_cleared_input_frag_stencil))
                 : (ms ? MODULE(hk_read_cleared_input_frag_ms)
                       : MODULE(hk_read_cleared_input_frag));
   const VkPipeline first = create_subpass_pipeline(
      pass, 0, samples, vs, write_fs, a == COLOR, a == DEPTH);
   const VkPipeline second =
      use == AS_INPUT
         ? create_subpass_pipeline(pass, 1, samples, vs, read_fs, true, false)
         : create_subpass_pipeline(pass, 1, samples, vs, write_fs, a == COLOR,
                                   a == DEPTH);

   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);
   begin_pass(cb, pass, fb);
   draw(cb, first, RENDERS);
   const struct hk_cs *drawn = last_stream(cmd, NULL);
   CHECK(drawn && drawn->type == HK_CS_VDM);
   const uint64_t drawn_seq = drawn->sync.seq;
   PROC(CmdNextSubpass)(cb, VK_SUBPASS_CONTENTS_INLINE);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);
   draw(cb, second, RENDERS);
   PROC(CmdEndRenderPass)(cb);
   const struct hk_cs *user = last_stream(cmd, NULL);
   CHECK(user && user->stats.cmds && user->sync.seq > drawn_seq);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   /* The second subpass uses a view that the first one didn't. As an attachment
    * the runtime clears it with the subpass's own render if all of its views
    * are new. */
   const bool more_views = view_masks[v].second & ~view_masks[v].first;
   const bool all_new = !(view_masks[v].second & view_masks[v].first);
   const bool expected = more_views && (use == AS_INPUT || !all_new);

   unsigned clears = 0, wrong = 0;
   const char *how = "";
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->sync.seq <= drawn_seq || cs->sync.seq >= user->sync.seq)
         continue;
      clears++;
      wrong += !waits(user->sync.dep, cs);
      how = waiting(user, cs);
   }
   printf("%s multiview %s, %u sample%s, views %u then %u as %-10s: "
          "%u clear stream%s between%s%s%s\n",
          agx_chip_name(dev->dev.chip), aspects[a].name, samples,
          ms ? "s" : " ", view_masks[v].first, view_masks[v].second, uses[use],
          clears, clears == 1 ? "" : "s", clears ? ", waits: " : "", how,
          wrong ? " WRONG" : "");
   CHECK((clears > 0) == expected);
   failures += wrong != 0;

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   PROC(DestroyPipeline)(device, first, NULL);
   PROC(DestroyPipeline)(device, second, NULL);
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyShaderModule)(device, write_fs, NULL);
   PROC(DestroyShaderModule)(device, read_fs, NULL);
   PROC(DestroyFramebuffer)(device, fb, NULL);
   PROC(DestroyRenderPass)(device, pass, NULL);
   destroy_target(&x);
   destroy_target(&y);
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
   const VkPhysicalDeviceMultiviewFeatures multiview = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES,
      .multiview = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .sampleRateShading = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &multiview,
      .pEnabledFeatures = &features,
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

   for (unsigned i = 0; i < ASPECTS * WRITERS * HOWS; ++i) {
      const enum aspect a = i / (WRITERS * HOWS);
      const enum writer writer = i / HOWS % WRITERS;
      const enum how how = i % HOWS;
      /* A pass with depth is always a render. */
      if (a == DEPTH && writer == PLAIN_TRIANGLES)
         continue;
      context = hows[how];
      for (unsigned to = TO_LOAD; to <= TO_READ; ++to) {
         for (unsigned second = 0; second < SECONDS; ++second)
            check(a, how, to, second, writer);
      }
   }

   context = "multiview";
   for (unsigned i = 0; i < ASPECTS * 2 * USES; ++i) {
      for (unsigned v = 0; v < ARRAY_SIZE(view_masks); ++v)
         check_views(
            i / (2 * USES), i % USES, v,
            i / USES % 2 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT);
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
