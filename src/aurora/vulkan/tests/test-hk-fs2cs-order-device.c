/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The order between full-screen passes that run as dispatches of one compute
 * stream (run under the no-op DRM shim, one run per chip).
 *
 * A pass samples an image, and a later pass writes it. A barrier from color
 * attachment output to color attachment output between them covers the
 * fragment shader of the first pass, so the stream needs a flush between the
 * two, whichever image the barrier names. If the later pass writes something
 * else, the passes may overlap.
 *
 * What the first pass samples is not known if its descriptors may still change
 * after they are bound. Then the layout of the written image decides: shaders
 * do not read an image in VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, so there
 * was a transition since, and the image barrier for it orders the two. A render
 * pass object can do the transition without one.
 *
 * The dispatch does not apply the depth bias, so a pass whose fragment shader
 * reads gl_FragCoord.z with a depth bias has to stay a render.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_fs2cs_order_shaders.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *dev;
static VkDevice device;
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

#define SIZE   256
#define FORMAT VK_FORMAT_R32_UINT

/* SOURCE is only ever sampled and OTHER never used by a pass. */
enum image { SOURCE, W, X, Y, Z, OTHER, NUM_IMAGES };

static VkImage images[NUM_IMAGES];
static VkImageView views[NUM_IMAGES];

/* Sets with the images the driver knows, and sets that may be updated after
 * they are bound. */
enum reads { KNOWN, UNKNOWN, NUM_READS };

static struct {
   VkDescriptorSetLayout set_layout;
   VkDescriptorPool set_pool;
   VkDescriptorSet sets[NUM_IMAGES];
   VkPipelineLayout layout;
   VkPipeline pipeline;
} binds[NUM_READS];

/* Clears its attachment, takes it from VK_IMAGE_LAYOUT_GENERAL to
 * VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, and depends on what comes before
 * it from color attachment output to color attachment output. */
static VkRenderPass render_pass;
static VkFramebuffer framebuffers[NUM_IMAGES];
static VkPipeline render_pass_pipeline;

static void
draw(VkCommandBuffer cb, VkPipeline pipeline, enum image sampled,
     enum reads reads)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   PROC(CmdBindDescriptorSets)
   (cb, VK_PIPELINE_BIND_POINT_GRAPHICS, binds[reads].layout, 0, 1,
    &binds[reads].sets[sampled], 0, NULL);
   PROC(CmdDraw)(cb, 3, 1, 0, 0);
}

static void
pass_with(VkCommandBuffer cb, enum image target, VkImageLayout layout,
          VkPipeline pipeline, enum image sampled, enum reads reads)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = views[target],
      .imageLayout = layout,
      .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &info);
   draw(cb, pipeline, sampled, reads);
   PROC(CmdEndRendering)(cb);
}

static void
pass(VkCommandBuffer cb, enum image target, VkImageLayout layout,
     enum image sampled, enum reads reads)
{
   pass_with(cb, target, layout, binds[reads].pipeline, sampled, reads);
}

static void
render_pass_object(VkCommandBuffer cb, enum image target, enum image sampled)
{
   const VkClearValue clear = {0};
   const VkRenderPassBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = render_pass,
      .framebuffer = framebuffers[target],
      .renderArea.extent = {SIZE, SIZE},
      .clearValueCount = 1,
      .pClearValues = &clear,
   };
   const VkSubpassBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO,
      .contents = VK_SUBPASS_CONTENTS_INLINE,
   };
   const VkSubpassEndInfo end = {.sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
   PROC(CmdBeginRenderPass2)(cb, &info, &begin);
   draw(cb, render_pass_pipeline, sampled, KNOWN);
   PROC(CmdEndRenderPass2)(cb, &end);
}

#define ATT_STAGE VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
#define ATT_WRITE VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT

static void
memory_barrier(VkCommandBuffer cb)
{
   const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = ATT_STAGE,
      .srcAccessMask = ATT_WRITE,
      .dstStageMask = ATT_STAGE,
      .dstAccessMask = ATT_WRITE,
   };
   PROC(CmdPipelineBarrier2)
   (cb, &(VkDependencyInfo){
           .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
           .memoryBarrierCount = 1,
           .pMemoryBarriers = &barrier,
        });
}

static void
image_barrier(VkCommandBuffer cb, enum image image,
              VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
              VkImageLayout old_layout, VkImageLayout new_layout)
{
   const VkImageMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = ATT_STAGE,
      .dstAccessMask = ATT_WRITE,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = images[image],
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   PROC(CmdPipelineBarrier2)
   (cb, &(VkDependencyInfo){
           .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
           .imageMemoryBarrierCount = 1,
           .pImageMemoryBarriers = &barrier,
        });
}

enum barrier {
   NONE,
   MEMORY,
   IMAGE_OTHER,
   IMAGE_X,
   /* From VK_IMAGE_LAYOUT_GENERAL to VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    * for the image that pass C writes. */
   TRANSITION,
   TRANSITION_MEMORY,
};

/* How pass C writes its image: in VK_IMAGE_LAYOUT_GENERAL, in
 * VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, or with the render pass object. */
enum write { GENERAL, ATTACHMENT, RENDER_PASS };

/* What orders pass C after pass B in the stream: nothing, the ordering record
 * of the launch before the barrier, or a flush. */
enum order { OVERLAP = 1, RECORD = 2, FLUSH = 4 };

struct test {
   const char *name;
   enum reads reads;
   enum barrier barrier;
   unsigned between;
   enum image target;
   enum write write;
   /* On M1 and M2, and on later chips. */
   unsigned agx2, agx3;
   /* Pure WAR behind a deferred attachment barrier: single-die AGX3 without
    * memory-scoped ordering records keeps the preceding launch's weak ordering
    * record before pass C instead of emitting a strong cache flush. */
   bool war_only;
};

static bool failed;

/* Pass A writes X, pass B samples W and writes Z, then a barrier, some passes
 * on Y, and pass C writes the target. */
static void
check(VkCommandPool pool, const struct test *t)
{
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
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
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

   const bool transition =
      t->barrier == TRANSITION || t->barrier == TRANSITION_MEMORY;
   for (enum image i = 0; i < NUM_IMAGES; ++i) {
      image_barrier(cb, i, VK_PIPELINE_STAGE_2_NONE, 0,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    i == t->target && t->write == ATTACHMENT && !transition
                       ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                       : VK_IMAGE_LAYOUT_GENERAL);
   }

   /* The driver ends a pass when it knows what follows. Do not wait for that
    * where this looks at the stream. */
   pass(cb, X, VK_IMAGE_LAYOUT_GENERAL, SOURCE, t->reads);
   hk_fs2cs_release_end(cmd);
   const struct hk_cs *cs = cmd->current_cs.cs;
   bool joined = cs && (cs->sync.kind & HK_SYNC_GFX) && cs->stats.cmds;
   const size_t full_launch_B =
      joined
         ? (size_t)((const uint8_t *)cs->current - (const uint8_t *)cs->start)
         : 0;
   uint32_t cmds = joined ? cs->stats.cmds : 0;
   pass(cb, Z, VK_IMAGE_LAYOUT_GENERAL, W, t->reads);
   hk_fs2cs_release_end(cmd);
   joined = joined && cmd->current_cs.cs == cs && cs->stats.cmds > cmds &&
            (t->reads == UNKNOWN) == (cs->fs2cs_reads.bloom == UINT64_MAX);

   cmds = joined ? cs->stats.cmds : 0;
   const uint32_t flushes = joined ? cs->stats.flushes : 0;
   if (t->barrier == IMAGE_OTHER || t->barrier == IMAGE_X) {
      image_barrier(cb, t->barrier == IMAGE_X ? X : OTHER, ATT_STAGE, ATT_WRITE,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
   } else if (transition) {
      image_barrier(cb, t->target, ATT_STAGE, ATT_WRITE,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   }
   if (t->barrier == MEMORY || t->barrier == TRANSITION_MEMORY)
      memory_barrier(cb);
   /* M1 and M2 have no such record. */
   const bool barrier_record =
      joined && !agx2 && cs->app_dispatch_end != cs->current;
   for (unsigned i = 0; i < t->between; ++i) {
      pass(cb, Y, VK_IMAGE_LAYOUT_GENERAL, SOURCE, KNOWN);
      hk_fs2cs_release_end(cmd);
   }
   const uint8_t *const before_c =
      joined ? (const uint8_t *)cs->current : NULL;
   uint32_t tail_before_c = 0;
   const bool have_tail_before_c =
      joined && !agx2 &&
      before_c >= (const uint8_t *)cs->start + AGX3_CDM_BARRIER_SIZE;
   if (have_tail_before_c)
      memcpy(&tail_before_c, before_c - AGX3_CDM_BARRIER_SIZE,
             sizeof(tail_before_c));
   if (t->write == RENDER_PASS) {
      render_pass_object(cb, t->target, SOURCE);
   } else {
      pass(cb, t->target,
           t->write == ATTACHMENT ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                  : VK_IMAGE_LAYOUT_GENERAL,
           SOURCE, KNOWN);
   }
   hk_fs2cs_release_end(cmd);
   joined = joined && cmd->current_cs.cs == cs &&
            cs->stats.cmds > cmds + t->between;

   if (joined) {
      const uint32_t found = cs->stats.flushes - flushes;
      uint32_t tail_after_c = 0;
      if (have_tail_before_c)
         memcpy(&tail_after_c, before_c - AGX3_CDM_BARRIER_SIZE,
                sizeof(tail_after_c));
      const bool pass_c_kept_record =
         have_tail_before_c && !found &&
         (size_t)((const uint8_t *)cs->current - before_c) == full_launch_B &&
         tail_after_c == tail_before_c;
      const bool record = barrier_record || pass_c_kept_record;
      const enum order order = found ? FLUSH : record ? RECORD : OVERLAP;
      const bool agx3_war_weak =
         !agx2 && agx_chip_is_agx3_single_die(dev->dev.chip) &&
         !agx_cdm_ordering_memory_scope(&dev->dev);
      const unsigned expected =
         agx2 ? t->agx2 : (t->war_only && agx3_war_weak ? RECORD : t->agx3);
      const bool ok = (order & expected) != 0;
      printf("%s %-52s %u flushes%s, expected%s%s%s\n", ok ? "ok  " : "FAIL",
             t->name, found, record ? " and a record" : "",
             expected & OVERLAP ? " overlap" : "",
             expected & RECORD ? " record" : "",
             expected & FLUSH ? " flush" : "");
      failed |= !ok;
   } else {
      printf("FAIL %-52s not all passes ran in one compute stream\n", t->name);
      failed = true;
   }
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

static const struct test tests[] = {
   /* M1 and M2 order each pass after the one before it without a barrier
    * (hk_CmdEndRendering()), and take the flush of a global barrier at once. */
   {"no barrier, write W",
    KNOWN, NONE, 0, W, GENERAL, FLUSH, OVERLAP, false},
   {"memory barrier, write W",
    KNOWN, MEMORY, 0, W, GENERAL, FLUSH, FLUSH, true},
   {"memory barrier, write Y, write W",
    KNOWN, MEMORY, 1, W, GENERAL, FLUSH, FLUSH, true},
   {"memory barrier, write Y",
    KNOWN, MEMORY, 0, Y, GENERAL, FLUSH, OVERLAP, false},
   {"memory barrier, write X",
    KNOWN, MEMORY, 0, X, GENERAL, FLUSH, FLUSH, false},
   {"image barrier on X, write W",
    KNOWN, IMAGE_X, 0, W, GENERAL, FLUSH, FLUSH, false},
   /* M3 and later keep the ordering record of pass B here. */
   {"image barrier on another image, write W",
    KNOWN, IMAGE_OTHER, 0, W, GENERAL, FLUSH, RECORD, false},
   {"image barrier on another image, write Y",
    KNOWN, IMAGE_OTHER, 0, Y, GENERAL, OVERLAP, RECORD, false},

   /* The layout is that of an attachment because of the barrier itself. */
   {"transition of W, write W",
    KNOWN, TRANSITION, 0, W, ATTACHMENT, FLUSH, RECORD, false},
   {"unknown reads, transition of W, write W",
    UNKNOWN, TRANSITION, 0, W, ATTACHMENT, FLUSH, RECORD, false},
   {"unknown reads, transition of W, memory barrier, write W",
    UNKNOWN, TRANSITION_MEMORY, 0, W, ATTACHMENT, FLUSH, RECORD | FLUSH, false},

   /* The layout tells that pass B did not read Y. */
   {"unknown reads, memory barrier, write Y",
    UNKNOWN, MEMORY, 0, Y, ATTACHMENT, FLUSH, OVERLAP, false},
   {"unknown reads, memory barrier, write Y in GENERAL",
    UNKNOWN, MEMORY, 0, Y, GENERAL, FLUSH, FLUSH, true},

   /* The layout tells nothing: the transition comes with the pass. */
   {"render pass object, write W",
    KNOWN, NONE, 0, W, RENDER_PASS, FLUSH, FLUSH, true},
   {"render pass object, write Y",
    KNOWN, NONE, 0, Y, RENDER_PASS, FLUSH, OVERLAP, false},
   {"unknown reads, render pass object, write Y",
    UNKNOWN, NONE, 0, Y, RENDER_PASS, FLUSH, FLUSH, true},
};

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

/* For the render pass object, or for dynamic rendering without one. */
static VkPipeline
create_pipeline(VkShaderModule vs, VkShaderModule fs, VkPipelineLayout layout,
                VkRenderPass rp, bool depth_bias)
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
      .depthBiasEnable = depth_bias,
      .depthBiasSlopeFactor = depth_bias ? 1.0f : 0.0f,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkFormat format = FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = rp ? NULL : &rendering,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .layout = layout,
      .renderPass = rp,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
}

/* Descriptor sets for each image, and a pipeline for them. */
static void
create_binds(enum reads reads, VkSampler sampler, VkShaderModule vs,
             VkShaderModule fs)
{
   const bool update_after_bind = reads == UNKNOWN;
   const VkDescriptorBindingFlags flags =
      update_after_bind ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT : 0;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1,
      .pBindingFlags = &flags,
   };
   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &flags_info,
      .flags = update_after_bind
                  ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT
                  : 0,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_layout_info, NULL,
                                         &binds[reads].set_layout) ==
         VK_SUCCESS);
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &binds[reads].set_layout,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL,
                                    &binds[reads].layout) == VK_SUCCESS);
   const VkDescriptorPoolSize pool_size = {
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NUM_IMAGES};
   const VkDescriptorPoolCreateInfo set_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = update_after_bind
                  ? VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT
                  : 0,
      .maxSets = NUM_IMAGES,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   CHECK(PROC(CreateDescriptorPool)(device, &set_pool_info, NULL,
                                    &binds[reads].set_pool) == VK_SUCCESS);

   for (enum image i = 0; i < NUM_IMAGES; ++i) {
      const VkDescriptorSetAllocateInfo set_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = binds[reads].set_pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &binds[reads].set_layout,
      };
      CHECK(PROC(AllocateDescriptorSets)(device, &set_info,
                                         &binds[reads].sets[i]) == VK_SUCCESS);
      const VkDescriptorImageInfo image_info = {
         .sampler = sampler,
         .imageView = views[i],
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkWriteDescriptorSet write = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = binds[reads].sets[i],
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &image_info,
      };
      PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);
   }

   binds[reads].pipeline =
      create_pipeline(vs, fs, binds[reads].layout, VK_NULL_HANDLE, false);
}

static void
create_render_pass(void)
{
   const VkAttachmentDescription2 att = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
      .format = FORMAT,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
      .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkAttachmentReference2 ref = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
      .attachment = 0,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
   };
   const VkSubpassDescription2 subpass = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ref,
   };
   const VkSubpassDependency2 dep = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2,
      .srcSubpass = VK_SUBPASS_EXTERNAL,
      .dstSubpass = 0,
      .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkRenderPassCreateInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
      .attachmentCount = 1,
      .pAttachments = &att,
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = 1,
      .pDependencies = &dep,
   };
   CHECK(PROC(CreateRenderPass2)(device, &info, NULL, &render_pass) ==
         VK_SUCCESS);
   for (enum image i = 0; i < NUM_IMAGES; ++i) {
      const VkFramebufferCreateInfo fb = {
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = render_pass,
         .attachmentCount = 1,
         .pAttachments = &views[i],
         .width = SIZE,
         .height = SIZE,
         .layers = 1,
      };
      CHECK(PROC(CreateFramebuffer)(device, &fb, NULL, &framebuffers[i]) ==
            VK_SUCCESS);
   }
}

/* Whether a pass that is the first in its command buffer runs as a dispatch. */
static void
check_depth_bias(VkCommandPool pool, VkShaderModule vs, VkShaderModule fs,
                 bool reads_z, bool depth_bias)
{
   VkPipeline pipeline =
      create_pipeline(vs, fs, binds[KNOWN].layout, VK_NULL_HANDLE, depth_bias);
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
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   image_barrier(cb, X, VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_GENERAL);

   pass_with(cb, X, VK_IMAGE_LAYOUT_GENERAL, pipeline, SOURCE, KNOWN);
   hk_fs2cs_release_end(cmd);
   const struct hk_cs *cs = cmd->current_cs.cs;
   const bool dispatch = cs && (cs->sync.kind & HK_SYNC_GFX) && cs->stats.cmds;
   const bool ok = dispatch == !(reads_z && depth_bias);
   printf("%s depth bias %-3s, gl_FragCoord.z %-8s runs as a %s\n",
          ok ? "ok  " : "FAIL", depth_bias ? "on" : "off",
          reads_z ? "read" : "not read", dispatch ? "dispatch" : "render");
   failed |= !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   PROC(DestroyPipeline)(device, pipeline, NULL);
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
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >= VK_SUCCESS &&
         count == 1);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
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
      .pQueueCreateInfos = &queue,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkSamplerCreateInfo sampler_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
   };
   VkSampler sampler;
   CHECK(PROC(CreateSampler)(device, &sampler_info, NULL, &sampler) ==
         VK_SUCCESS);
   VkDeviceMemory memory[NUM_IMAGES];
   for (enum image i = 0; i < NUM_IMAGES; ++i) {
      const VkImageCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = FORMAT,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      CHECK(PROC(CreateImage)(device, &info, NULL, &images[i]) == VK_SUCCESS);
      VkMemoryRequirements req;
      PROC(GetImageMemoryRequirements)(device, images[i], &req);
      const VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
      };
      CHECK(PROC(AllocateMemory)(device, &mai, NULL, &memory[i]) == VK_SUCCESS);
      CHECK(PROC(BindImageMemory)(device, images[i], memory[i], 0) ==
            VK_SUCCESS);
      const VkImageViewCreateInfo view_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = images[i],
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = FORMAT,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      CHECK(PROC(CreateImageView)(device, &view_info, NULL, &views[i]) ==
            VK_SUCCESS);
   }

   VkShaderModule vs =
      shader_module(hk_fs2cs_order_vert, sizeof(hk_fs2cs_order_vert));
   VkShaderModule fs =
      shader_module(hk_fs2cs_order_frag, sizeof(hk_fs2cs_order_frag));
   VkShaderModule fs_depth = shader_module(hk_fs2cs_order_depth_frag,
                                           sizeof(hk_fs2cs_order_depth_frag));
   for (enum reads i = 0; i < NUM_READS; ++i)
      create_binds(i, sampler, vs, fs);
   create_render_pass();
   render_pass_pipeline =
      create_pipeline(vs, fs, binds[KNOWN].layout, render_pass, false);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) == VK_SUCCESS);

   printf("%s\n", agx_chip_name(dev->dev.chip));
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i)
      check(pool, &tests[i]);
   for (unsigned i = 0; i < 4; ++i)
      check_depth_bias(pool, vs, i & 1 ? fs_depth : fs, i & 1, i & 2);

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyPipeline)(device, render_pass_pipeline, NULL);
   PROC(DestroyRenderPass)(device, render_pass, NULL);
   for (enum reads i = 0; i < NUM_READS; ++i) {
      PROC(DestroyPipeline)(device, binds[i].pipeline, NULL);
      PROC(DestroyPipelineLayout)(device, binds[i].layout, NULL);
      PROC(DestroyDescriptorPool)(device, binds[i].set_pool, NULL);
      PROC(DestroyDescriptorSetLayout)(device, binds[i].set_layout, NULL);
   }
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyShaderModule)(device, fs, NULL);
   PROC(DestroyShaderModule)(device, fs_depth, NULL);
   for (enum image i = 0; i < NUM_IMAGES; ++i) {
      PROC(DestroyFramebuffer)(device, framebuffers[i], NULL);
      PROC(DestroyImageView)(device, views[i], NULL);
      PROC(DestroyImage)(device, images[i], NULL);
      PROC(FreeMemory)(device, memory[i], NULL);
   }
   PROC(DestroySampler)(device, sampler, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
