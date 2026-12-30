/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Which full-screen passes run as a dispatch: those whose draw comes from a
 * secondary command buffer, and passes in a row (run under the no-op DRM shim,
 * one run per chip).
 *
 * DXVK records the contents of a pass in a secondary on tilers. The only draw
 * of such a pass runs as a dispatch, like an inline one, if the pass gets all
 * its commands from secondaries. Each test counts the passes that ran as a
 * dispatch and the draws left in renders: together these are all the draws the
 * test recorded, so that none is lost or done twice.
 *
 * The draw waits for the end of the pass with the state that the secondary left
 * bound. Some tests look at what the dispatch, or the draw that is recorded
 * instead, then reads its inputs from (note_dispatch(), replayed).
 *
 * The end of the pass waits in turn, until the driver knows what follows
 * (hk_fs2cs_hold_end()): passes on one target are one render, passes on many
 * targets are dispatches in one compute stream, and what a pass on its own is
 * depends on its size.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_fs2cs_order_shaders.h"
#include "hk_fs2cs_secondary_shaders.h"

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

#define SIZE   128
#define FORMAT VK_FORMAT_R32_UINT
#define CHAIN  16

/* SOURCE is only sampled. LARGE has more pixels than a dispatch may cover, and
 * MEDIUM_* as many as it may cover in a stream with other work. No shader can
 * write COMPRESSIBLE, so that its layout may be compressed. */
enum image {
   SOURCE,
   X,
   Y,
   LARGE,
   COMPRESSIBLE,
   MEDIUM_A,
   MEDIUM_B,
   TARGETS,
   NUM_IMAGES = TARGETS + CHAIN,
};

static uint32_t
image_size(enum image image)
{
   if (image == LARGE)
      return 1024;
   if (image != MEDIUM_A && image != MEDIUM_B)
      return SIZE;

   uint32_t size = SIZE;
   while (4 * size * size <= hk_fs2cs_max_pixels(dev->dev.chip))
      size *= 2;
   return size;
}

/* For dynamic rendering, without and with vertices and push constants, a render
 * pass object with one subpass that writes X, and one with two subpasses that
 * write X and Y. */
enum pipeline {
   DYNAMIC,
   DYNAMIC_INPUTS,
   ONE_SUBPASS,
   SUBPASS_0,
   SUBPASS_1,
   NUM_PIPELINES
};

static VkImage images[NUM_IMAGES];
static VkImageView views[NUM_IMAGES];
static VkDeviceMemory image_memory[NUM_IMAGES];
static VkSampler sampler;
static VkDescriptorSetLayout set_layout;
static VkDescriptorPool set_pool;
static VkDescriptorSet set;
static VkPipelineLayout layout;
static VkPipeline pipelines[NUM_PIPELINES];
/* One subpass, two subpasses, and one that loads its target. */
static VkRenderPass render_passes[3];
static VkFramebuffer framebuffers[3];
static VkPipeline compute_pipeline;
static VkCommandPool pool;
static VkQueryPool occlusion_pool, timestamp_pool, primitives_pool;
static VkBuffer buffer;
static VkDeviceMemory buffer_memory;
/* The vertices and indices of DYNAMIC_INPUTS in the buffer. */
#define VERTEX_OFFSET 1024
#define INDEX_OFFSET  2048

struct push_constants {
   float scale[2];
   uint32_t add;
};

/* What the chip has, and what the device was created with. */
static bool conditional_rendering, descriptor_buffer, nested_command_buffer;

static VkCommandBuffer
allocate(VkCommandBufferLevel level)
{
   const VkCommandBufferAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = level,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &info, &cb) == VK_SUCCESS);
   return cb;
}

static VkCommandBuffer
begin_primary(void)
{
   VkCommandBuffer cb = allocate(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &info) == VK_SUCCESS);
   return cb;
}

/* A secondary for the contents of a pass that uses the pipeline. */
static VkCommandBuffer
begin_secondary_with(enum pipeline pipeline, VkCommandBufferUsageFlags usage,
                     bool occlusion, bool conditional)
{
   const VkFormat format = FORMAT;
   const VkCommandBufferInheritanceConditionalRenderingInfoEXT cond = {
      .sType =
         VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT,
      .conditionalRenderingEnable = VK_TRUE,
   };
   const VkCommandBufferInheritanceRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .pNext = conditional ? &cond : NULL,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const bool object = pipeline >= ONE_SUBPASS;
   const VkCommandBufferInheritanceInfo inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = object ? NULL : &rendering,
      .renderPass =
         object ? render_passes[pipeline != ONE_SUBPASS] : VK_NULL_HANDLE,
      .subpass = pipeline == SUBPASS_1,
      .framebuffer =
         object ? framebuffers[pipeline != ONE_SUBPASS] : VK_NULL_HANDLE,
      .occlusionQueryEnable = occlusion,
   };
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = usage | VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
      .pInheritanceInfo = &inheritance,
   };
   VkCommandBuffer cb = allocate(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
   CHECK(PROC(BeginCommandBuffer)(cb, &info) == VK_SUCCESS);
   return cb;
}

static VkCommandBuffer
begin_secondary(enum pipeline pipeline)
{
   return begin_secondary_with(
      pipeline, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, false, false);
}

static void
end(VkCommandBuffer cb)
{
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
}

static void
execute(VkCommandBuffer cb, VkCommandBuffer secondary)
{
   PROC(CmdExecuteCommands)(cb, 1, &secondary);
}

/* All the state a draw needs, in the order in which DXVK sets it. */
static void
bind(VkCommandBuffer cb, enum pipeline pipeline)
{
   const VkViewport viewport = {.width = image_size(LARGE),
                                .height = image_size(LARGE),
                                .maxDepth = 1};
   const VkRect2D scissor = {.extent = {image_size(LARGE), image_size(LARGE)}};
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                         pipelines[pipeline]);
   PROC(CmdSetViewportWithCount)(cb, 1, &viewport);
   PROC(CmdSetScissorWithCount)(cb, 1, &scissor);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);
}

static void
bind_and_draw(VkCommandBuffer cb, enum pipeline pipeline)
{
   bind(cb, pipeline);
   PROC(CmdDraw)(cb, 3, 1, 0, 0);
}

/* A secondary with one draw. */
static VkCommandBuffer
draw_secondary(enum pipeline pipeline)
{
   VkCommandBuffer cb = begin_secondary(pipeline);
   bind_and_draw(cb, pipeline);
   end(cb);
   return cb;
}

static VkCommandBuffer
empty_secondary(void)
{
   VkCommandBuffer cb = begin_secondary(DYNAMIC);
   end(cb);
   return cb;
}

#define SECONDARY VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT
#define INLINE    VK_RENDERING_CONTENTS_INLINE_BIT_KHR

static void
begin_pass_with(VkCommandBuffer cb, enum image target, VkRenderingFlags flags,
                VkAttachmentLoadOp load_op)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = views[target],
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = load_op,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = flags,
      .renderArea.extent = {image_size(target), image_size(target)},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &info);
}

static void
begin_pass(VkCommandBuffer cb, enum image target, VkRenderingFlags flags)
{
   begin_pass_with(cb, target, flags, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
}

static void
end_pass(VkCommandBuffer cb)
{
   PROC(CmdEndRendering)(cb);
}

/* A pass the way DXVK records it. */
static void
secondary_pass(VkCommandBuffer cb, enum image target, VkCommandBuffer secondary)
{
   begin_pass(cb, target, SECONDARY);
   execute(cb, secondary);
   end_pass(cb);
}

#define LOADS 2

static void
begin_render_pass(VkCommandBuffer cb, unsigned object,
                  VkSubpassContents contents)
{
   const VkClearValue clear[2] = {0};
   const VkRenderPassBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = render_passes[object],
      .framebuffer = framebuffers[object],
      .renderArea.extent = {SIZE, SIZE},
      .clearValueCount = ARRAY_SIZE(clear),
      .pClearValues = clear,
   };
   const VkSubpassBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO,
      .contents = contents,
   };
   PROC(CmdBeginRenderPass2)(cb, &info, &begin);
}

static void
next_subpass(VkCommandBuffer cb, VkSubpassContents contents)
{
   const VkSubpassBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO,
      .contents = contents,
   };
   const VkSubpassEndInfo end = {.sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
   PROC(CmdNextSubpass2)(cb, &begin, &end);
}

static void
end_render_pass(VkCommandBuffer cb)
{
   const VkSubpassEndInfo end = {.sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
   PROC(CmdEndRenderPass2)(cb, &end);
}

static void
attachment_barrier(VkCommandBuffer cb, VkPipelineStageFlags2 dst_stage,
                   VkAccessFlags2 dst_access)
{
   const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
   };
   PROC(CmdPipelineBarrier2)(cb, &(VkDependencyInfo){
                                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                    .memoryBarrierCount = 1,
                                    .pMemoryBarriers = &barrier,
                                 });
}

static void
memory_barrier(VkCommandBuffer cb)
{
   attachment_barrier(
      cb,
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
}

/* As if a command followed that is neither a pass nor a dispatch. */
static void
release_end(VkCommandBuffer cb)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   hk_fs2cs_release_end(cmd);
}

/* --- What a dispatch and a draw read their inputs from --- */

/* The last dispatch, with the root table and the parameters uploaded for it,
 * but without the addresses of uploads that every pass makes for itself. */
struct dispatch {
   const struct hk_shader *shader;
   struct hk_root_descriptor_table root;
   struct hk_fs2cs_params params;
};
static struct dispatch dispatched;

/* The last deferred draw that was recorded as a draw. */
static struct {
   struct hk_root_descriptor_table root;
   uint64_t index_buffer;
} replayed;

/* No dispatch can be recorded, as if out of memory. */
static bool fail_dispatches;

static void
read_upload(struct hk_cmd_buffer *cmd, uint64_t gpu, void *dst, size_t size)
{
   list_for_each_entry(struct hk_cmd_bo, bo, &cmd->uploader.main.bos, link) {
      if (gpu >= bo->addr && gpu + size <= bo->addr + bo->size) {
         memcpy(dst, (const uint8_t *)bo->map + (gpu - bo->addr), size);
         return;
      }
   }
   CHECK(!"an upload of the command buffer");
}

/* Whether to go on and record the dispatch. */
static bool
note_dispatch(struct hk_cmd_buffer *cmd, const struct hk_shader *shader,
              uint64_t root_gpu)
{
   struct dispatch *d = &dispatched;
   memset(d, 0, sizeof(*d));
   d->shader = shader;
   read_upload(cmd, root_gpu, &d->root, hk_shader_root_size(shader));
   read_upload(cmd, d->root.draw.geometry_params, &d->params,
               sizeof(d->params));
   CHECK(d->root.root_desc_addr == root_gpu);
   d->root.root_desc_addr = 0;
   d->root.draw.geometry_params = 0;
   /* The render targets, after the set of the application. */
   CHECK(d->root.sets[1]);
   d->root.sets[1] = 0;
   return !fail_dispatches;
}

__typeof__(hk_fs2cs_dispatch_m5) __real_hk_fs2cs_dispatch_m5,
   __wrap_hk_fs2cs_dispatch_m5;
__typeof__(hk_fs2cs_dispatch_g17p) __real_hk_fs2cs_dispatch_g17p,
   __wrap_hk_fs2cs_dispatch_g17p;
__typeof__(hk_fs2cs_dispatch_agx2) __real_hk_fs2cs_dispatch_agx2,
   __wrap_hk_fs2cs_dispatch_agx2;
__typeof__(hk_fs2cs_replay_draw) __real_hk_fs2cs_replay_draw,
   __wrap_hk_fs2cs_replay_draw;

bool
__wrap_hk_fs2cs_dispatch_m5(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_shader *s,
                            const struct hk_root_descriptor_table *root_copy,
                            uint64_t root_gpu, uint32_t tiles_x,
                            uint32_t tiles_y, uint32_t wg_sz, void **record_out)
{
   return note_dispatch(cmd, s, root_gpu) &&
          __real_hk_fs2cs_dispatch_m5(cmd, cs, s, root_copy, root_gpu, tiles_x,
                                      tiles_y, wg_sz, record_out);
}

bool
__wrap_hk_fs2cs_dispatch_g17p(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              struct hk_shader *s,
                              const struct hk_root_descriptor_table *root_copy,
                              uint64_t root_gpu, uint32_t tiles_x,
                              uint32_t tiles_y, uint32_t wg_sz,
                              void **record_out)
{
   return note_dispatch(cmd, s, root_gpu) &&
          __real_hk_fs2cs_dispatch_g17p(cmd, cs, s, root_copy, root_gpu,
                                        tiles_x, tiles_y, wg_sz, record_out);
}

bool
__wrap_hk_fs2cs_dispatch_agx2(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              struct hk_shader *s, uint64_t root_gpu,
                              uint32_t tiles_x, uint32_t tiles_y,
                              uint32_t wg_sz, void **record_out)
{
   return note_dispatch(cmd, s, root_gpu) &&
          __real_hk_fs2cs_dispatch_agx2(cmd, cs, s, root_gpu, tiles_x, tiles_y,
                                        wg_sz, record_out);
}

void
__wrap_hk_fs2cs_replay_draw(struct hk_cmd_buffer *cmd, bool indexed,
                            uint32_t count, uint32_t first,
                            int32_t vertex_offset, uint32_t first_instance)
{
   replayed.root = cmd->state.gfx.descriptors.root;
   replayed.index_buffer = cmd->state.gfx.index.buffer.addr;
   __real_hk_fs2cs_replay_draw(cmd, indexed, count, first, vertex_offset,
                               first_instance);
}

static uint64_t
buffer_address(void)
{
   const VkBufferDeviceAddressInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buffer,
   };
   return PROC(GetBufferDeviceAddress)(device, &info);
}

/* A draw with a descriptor set, push constants, a vertex and an index buffer. */
static void
bind_and_draw_inputs(VkCommandBuffer cb, uint32_t add)
{
   const struct push_constants push = {{2.0f, 3.0f}, add};
   const VkDeviceSize offset = VERTEX_OFFSET;
   bind(cb, DYNAMIC_INPUTS);
   PROC(CmdPushConstants)(
      cb, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
      sizeof(push), &push);
   PROC(CmdBindVertexBuffers)(cb, 0, 1, &buffer, &offset);
   PROC(CmdBindIndexBuffer)(cb, buffer, INDEX_OFFSET, VK_INDEX_TYPE_UINT16);
   PROC(CmdDrawIndexed)(cb, 3, 1, 0, 0, 0);
}

static VkCommandBuffer
inputs_secondary(uint32_t add)
{
   VkCommandBuffer cb = begin_secondary(DYNAMIC_INPUTS);
   bind_and_draw_inputs(cb, add);
   end(cb);
   return cb;
}

static void
check_inputs(const struct hk_root_descriptor_table *root, uint64_t index_buffer,
             uint32_t add)
{
   VK_FROM_HANDLE(hk_descriptor_set, bound, set);
   const struct push_constants push = {{2.0f, 3.0f}, add};
   CHECK(root->sets[0] == hk_descriptor_set_addr(bound));
   CHECK(!memcmp(root->push, &push, sizeof(push)));
   CHECK(root->draw.attrib_base[0] == buffer_address() + VERTEX_OFFSET);
   CHECK(index_buffer == buffer_address() + INDEX_OFFSET);
}

/* Nothing that the secondary bound is left, as after any
 * vkCmdExecuteCommands(). Otherwise binding it again could be skipped. */
static void
check_unbound(VkCommandBuffer cb)
{
   static const struct hk_root_descriptor_table none;
   release_end(cb);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   CHECK(!cmd->state.fs2cs.pending && !cmd->state.fs2cs.holds_secondary_state);
   CHECK(!cmd->vk.last_graphics_pipeline);
   CHECK(!gfx->shaders[MESA_SHADER_VERTEX]);
   CHECK(!gfx->shaders[MESA_SHADER_FRAGMENT]);
   CHECK(!gfx->descriptors.bound_sets_mask);
   CHECK(!gfx->descriptors.root.sets[0]);
   CHECK(!memcmp(gfx->descriptors.root.push, none.push, sizeof(none.push)));
   CHECK(!gfx->vb[0].addr && !gfx->index.buffer.addr);
}

/* --- Passes that run as a dispatch --- */

static void
dxvk_pass(VkCommandBuffer cb)
{
   secondary_pass(cb, X, draw_secondary(DYNAMIC));
}

static void
dxvk_clear_quad(VkCommandBuffer cb)
{
   VkCommandBuffer sec = begin_secondary(DYNAMIC);
   bind(sec, DYNAMIC);
   PROC(CmdDraw)(sec, 6, 1, 0, 0);
   end(sec);
   begin_pass_with(cb, X, SECONDARY, VK_ATTACHMENT_LOAD_OP_CLEAR);
   execute(cb, sec);
   end_pass(cb);
}

/* DXVK binds its descriptor buffers in the primary again after the secondary,
 * before it ends the pass. */
static void
dxvk_descriptor_buffer(VkCommandBuffer cb)
{
   const VkDescriptorBufferBindingInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
      .address = buffer_address(),
      .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
   };
   VkCommandBuffer sec = draw_secondary(DYNAMIC);
   begin_pass(cb, X, SECONDARY);
   execute(cb, sec);
   PROC(CmdBindDescriptorBuffersEXT)(cb, 1, &info);
   end_pass(cb);
}

static void
dxvk_two_passes(VkCommandBuffer cb)
{
   secondary_pass(cb, X, draw_secondary(DYNAMIC));
   memory_barrier(cb);
   secondary_pass(cb, Y, draw_secondary(DYNAMIC));
}

/* The state of the secondary is gone after its pass, so the primary binds the
 * same pipeline again. */
static void
then_inline_pass(VkCommandBuffer cb)
{
   secondary_pass(cb, X, draw_secondary(DYNAMIC));
   check_unbound(cb);
   begin_pass(cb, Y, 0);
   bind_and_draw(cb, DYNAMIC);
   end_pass(cb);
}

static void
then_inline_render(VkCommandBuffer cb)
{
   secondary_pass(cb, X, draw_secondary(DYNAMIC));
   begin_pass(cb, Y, 0);
   bind(cb, DYNAMIC);
   PROC(CmdDraw)(cb, 27, 1, 0, 0);
   PROC(CmdDraw)(cb, 27, 1, 0, 0);
   end_pass(cb);
}

static VkCommandBuffer
reusable_secondary(void)
{
   VkCommandBuffer sec = begin_secondary_with(
      DYNAMIC, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, false, false);
   bind_and_draw(sec, DYNAMIC);
   end(sec);
   return sec;
}

static void
reused_in_two_passes(VkCommandBuffer cb)
{
   VkCommandBuffer sec = reusable_secondary();
   secondary_pass(cb, X, sec);
   secondary_pass(cb, Y, sec);
}

static void
reused_in_two_primaries(VkCommandBuffer cb)
{
   VkCommandBuffer sec = reusable_secondary();
   VkCommandBuffer other = begin_primary();
   secondary_pass(other, X, sec);
   secondary_pass(cb, Y, sec);
   end(other);
}

static void
draw_after_empty_secondary(VkCommandBuffer cb)
{
   const VkCommandBuffer secs[] = {empty_secondary(), draw_secondary(DYNAMIC)};
   begin_pass(cb, X, SECONDARY);
   PROC(CmdExecuteCommands)(cb, ARRAY_SIZE(secs), secs);
   end_pass(cb);
}

static void
draw_before_empty_secondary(VkCommandBuffer cb)
{
   const VkCommandBuffer secs[] = {draw_secondary(DYNAMIC), empty_secondary()};
   begin_pass(cb, X, SECONDARY);
   PROC(CmdExecuteCommands)(cb, ARRAY_SIZE(secs), secs);
   end_pass(cb);
}

static void
draw_in_second_execute(VkCommandBuffer cb)
{
   VkCommandBuffer sec = draw_secondary(DYNAMIC);
   begin_pass(cb, X, SECONDARY);
   execute(cb, empty_secondary());
   execute(cb, sec);
   end_pass(cb);
}

/* The draw keeps the scissor it was recorded with. */
static void
scissor_after_draw(VkCommandBuffer cb)
{
   const VkRect2D scissor = {0};
   VkCommandBuffer sec = begin_secondary(DYNAMIC);
   bind_and_draw(sec, DYNAMIC);
   PROC(CmdSetScissorWithCount)(sec, 1, &scissor);
   end(sec);
   secondary_pass(cb, X, sec);
}

static void
inline_draw_in_mixed_pass(VkCommandBuffer cb)
{
   begin_pass(cb, X, SECONDARY | INLINE);
   bind_and_draw(cb, DYNAMIC);
   end_pass(cb);
}

/* The dispatch reads what that of the same pass recorded inline reads. */
static void
same_inputs_as_inline(VkCommandBuffer cb)
{
   VkCommandBuffer other = begin_primary();
   begin_pass(other, X, 0);
   bind_and_draw_inputs(other, 5);
   end_pass(other);
   end(other);
   const struct dispatch expected = dispatched;
   check_inputs(&expected.root, expected.params.index_buffer_addr, 5);

   memset(&dispatched, 0, sizeof(dispatched));
   secondary_pass(cb, X, inputs_secondary(5));
   release_end(cb);
   CHECK(dispatched.shader == expected.shader);
   CHECK(!memcmp(&dispatched.root, &expected.root, sizeof(expected.root)));
   CHECK(
      !memcmp(&dispatched.params, &expected.params, sizeof(expected.params)));
   check_unbound(cb);
}

static void
render_pass_object(VkCommandBuffer cb)
{
   VkCommandBuffer sec = draw_secondary(ONE_SUBPASS);
   begin_render_pass(cb, 0, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
   execute(cb, sec);
   end_render_pass(cb);
}

static void
second_subpass(VkCommandBuffer cb)
{
   VkCommandBuffer sec = draw_secondary(SUBPASS_1);
   begin_render_pass(cb, 1, VK_SUBPASS_CONTENTS_INLINE);
   bind(cb, SUBPASS_0);
   PROC(CmdDraw)(cb, 27, 1, 0, 0);
   PROC(CmdDraw)(cb, 27, 1, 0, 0);
   next_subpass(cb, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
   execute(cb, sec);
   end_render_pass(cb);
}

/* A secondary that begins and ends passes itself. */
static VkCommandBuffer
begin_secondary_for_passes(void)
{
   const VkCommandBufferInheritanceInfo inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
   };
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .pInheritanceInfo = &inheritance,
   };
   VkCommandBuffer sec = allocate(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
   CHECK(PROC(BeginCommandBuffer)(sec, &info) == VK_SUCCESS);
   return sec;
}

static void
pass_in_secondary(VkCommandBuffer cb)
{
   VkCommandBuffer sec = begin_secondary_for_passes();
   begin_pass(sec, X, 0);
   bind_and_draw(sec, DYNAMIC);
   end_pass(sec);
   begin_render_pass(sec, 0, VK_SUBPASS_CONTENTS_INLINE);
   bind_and_draw(sec, ONE_SUBPASS);
   end_render_pass(sec);
   end(sec);
   execute(cb, sec);
}

/* --- Passes that stay renders --- */

static void
two_draws(VkCommandBuffer cb)
{
   VkCommandBuffer sec = begin_secondary(DYNAMIC);
   bind_and_draw(sec, DYNAMIC);
   PROC(CmdDraw)(sec, 3, 1, 0, 0);
   end(sec);
   secondary_pass(cb, X, sec);
}

static void
two_secondaries(VkCommandBuffer cb)
{
   const VkCommandBuffer secs[] = {draw_secondary(DYNAMIC),
                                   draw_secondary(DYNAMIC)};
   begin_pass(cb, X, SECONDARY);
   PROC(CmdExecuteCommands)(cb, ARRAY_SIZE(secs), secs);
   end_pass(cb);
}

/* The draw of the first is recorded before the second binds anything. */
static void
two_secondaries_with_inputs(VkCommandBuffer cb)
{
   const VkCommandBuffer secs[] = {inputs_secondary(5), inputs_secondary(6)};
   memset(&replayed, 0, sizeof(replayed));
   begin_pass(cb, X, SECONDARY);
   PROC(CmdExecuteCommands)(cb, ARRAY_SIZE(secs), secs);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   uint32_t add;
   memcpy(&add, replayed.root.push + offsetof(struct push_constants, add),
          sizeof(add));
   CHECK(add == 5);
   CHECK(!cmd->state.fs2cs.pending);
   end_pass(cb);
   check_unbound(cb);
}

/* At the end of the pass, the draw still has its state if there can be no
 * dispatch. */
static void
failed_dispatch(VkCommandBuffer cb)
{
   VkCommandBuffer sec = inputs_secondary(5);
   memset(&replayed, 0, sizeof(replayed));
   fail_dispatches = true;
   secondary_pass(cb, X, sec);
   release_end(cb);
   fail_dispatches = false;
   check_inputs(&replayed.root, replayed.index_buffer, 5);
   check_unbound(cb);
}

static void
two_executes(VkCommandBuffer cb)
{
   VkCommandBuffer first = draw_secondary(DYNAMIC);
   VkCommandBuffer second = draw_secondary(DYNAMIC);
   begin_pass(cb, X, SECONDARY);
   execute(cb, first);
   execute(cb, second);
   end_pass(cb);
}

static void
draw_in_first_execute(VkCommandBuffer cb)
{
   VkCommandBuffer sec = draw_secondary(DYNAMIC);
   begin_pass(cb, X, SECONDARY);
   execute(cb, sec);
   execute(cb, empty_secondary());
   end_pass(cb);
}

static void
mixed_pass(VkCommandBuffer cb)
{
   VkCommandBuffer sec = draw_secondary(DYNAMIC);
   begin_pass(cb, X, SECONDARY | INLINE);
   execute(cb, sec);
   end_pass(cb);
}

static void
mixed_pass_inline_draw(VkCommandBuffer cb)
{
   VkCommandBuffer sec = draw_secondary(DYNAMIC);
   begin_pass(cb, X, SECONDARY | INLINE);
   execute(cb, sec);
   bind_and_draw(cb, DYNAMIC);
   end_pass(cb);
}

static void
mixed_render_pass_object(VkCommandBuffer cb)
{
   VkCommandBuffer sec = draw_secondary(ONE_SUBPASS);
   begin_render_pass(
      cb, 0, VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR);
   execute(cb, sec);
   end_render_pass(cb);
}

/* The contents of the first subpass do not tell about the second. */
static void
mixed_second_subpass(VkCommandBuffer cb)
{
   VkCommandBuffer first = begin_secondary(SUBPASS_0);
   bind_and_draw(first, SUBPASS_0);
   bind_and_draw(first, SUBPASS_0);
   end(first);
   VkCommandBuffer second = draw_secondary(SUBPASS_1);
   begin_render_pass(cb, 1, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
   execute(cb, first);
   next_subpass(cb,
                VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR);
   execute(cb, second);
   end_render_pass(cb);
}

static void
suspended_pass(VkCommandBuffer cb)
{
   VkCommandBuffer first = draw_secondary(DYNAMIC);
   VkCommandBuffer second = draw_secondary(DYNAMIC);
   begin_pass(cb, X, SECONDARY | VK_RENDERING_SUSPENDING_BIT);
   execute(cb, first);
   end_pass(cb);
   begin_pass(cb, X, SECONDARY | VK_RENDERING_RESUMING_BIT);
   execute(cb, second);
   end_pass(cb);
}

static void
two_instances(VkCommandBuffer cb)
{
   VkCommandBuffer sec = begin_secondary(DYNAMIC);
   bind(sec, DYNAMIC);
   PROC(CmdDraw)(sec, 3, 9, 0, 0);
   end(sec);
   secondary_pass(cb, X, sec);
}

static void
large_target(VkCommandBuffer cb)
{
   secondary_pass(cb, LARGE, draw_secondary(DYNAMIC));
}

static void
clear_after_draw(VkCommandBuffer cb)
{
   const VkClearAttachment clear = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT};
   const VkClearRect rect = {.rect.extent = {SIZE / 2, SIZE / 2},
                             .layerCount = 1};
   VkCommandBuffer sec = begin_secondary(DYNAMIC);
   bind_and_draw(sec, DYNAMIC);
   PROC(CmdClearAttachments)(sec, 1, &clear, 1, &rect);
   end(sec);
   secondary_pass(cb, X, sec);
}

static void
timestamp_after_draw(VkCommandBuffer cb)
{
   PROC(CmdResetQueryPool)(cb, timestamp_pool, 0, 1);
   VkCommandBuffer sec = begin_secondary(DYNAMIC);
   bind_and_draw(sec, DYNAMIC);
   PROC(CmdWriteTimestamp2)(sec, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            timestamp_pool, 0);
   end(sec);
   secondary_pass(cb, X, sec);
}

static void
occlusion_query(VkCommandBuffer cb)
{
   VkCommandBuffer sec = begin_secondary_with(
      DYNAMIC, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, true, false);
   bind_and_draw(sec, DYNAMIC);
   end(sec);
   PROC(CmdResetQueryPool)(cb, occlusion_pool, 0, 1);
   PROC(CmdBeginQuery)(cb, occlusion_pool, 0, 0);
   secondary_pass(cb, X, sec);
   PROC(CmdEndQuery)(cb, occlusion_pool, 0);
}

/* A dispatch would add nothing to the query. The pass is inline because no
 * secondary may run while a query of this type is active. */
static void
primitives_query(VkCommandBuffer cb)
{
   PROC(CmdResetQueryPool)(cb, primitives_pool, 0, 1);
   PROC(CmdBeginQuery)(cb, primitives_pool, 0, 0);
   begin_pass(cb, X, 0);
   bind_and_draw(cb, DYNAMIC);
   end_pass(cb);
   PROC(CmdEndQuery)(cb, primitives_pool, 0);
}

static void
predicate(VkCommandBuffer cb)
{
   const VkConditionalRenderingBeginInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
      .buffer = buffer,
   };
   VkCommandBuffer sec = begin_secondary_with(
      DYNAMIC, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, false, true);
   bind_and_draw(sec, DYNAMIC);
   end(sec);
   PROC(CmdBeginConditionalRenderingEXT)(cb, &info);
   secondary_pass(cb, X, sec);
   PROC(CmdEndConditionalRenderingEXT)(cb);
}

/* M1 and M2 see at the end of the pass that a dispatch can not write a
 * compressed image that the pass loads. The draw still has its state then. */
static void
load_compressed(VkCommandBuffer cb)
{
   VkCommandBuffer sec = draw_secondary(DYNAMIC);
   begin_pass_with(cb, COMPRESSIBLE, SECONDARY, VK_ATTACHMENT_LOAD_OP_LOAD);
   execute(cb, sec);
   end_pass(cb);
}

static void
nested_secondary(VkCommandBuffer cb)
{
   VkCommandBuffer inner = draw_secondary(DYNAMIC);
   VkCommandBuffer outer = begin_secondary(DYNAMIC);
   execute(outer, inner);
   end(outer);
   secondary_pass(cb, X, outer);
}

/* --- Passes in a row --- */

static void
inline_pass(VkCommandBuffer cb, enum image target)
{
   begin_pass_with(cb, target, 0, VK_ATTACHMENT_LOAD_OP_LOAD);
   bind_and_draw(cb, DYNAMIC);
   end_pass(cb);
}

static void
dxvk_pass_on(VkCommandBuffer cb, enum image target)
{
   VkCommandBuffer sec = draw_secondary(DYNAMIC);
   begin_pass_with(cb, target, SECONDARY, VK_ATTACHMENT_LOAD_OP_LOAD);
   execute(cb, sec);
   end_pass(cb);
}

static void
one_target(VkCommandBuffer cb)
{
   for (unsigned i = 0; i < 4; ++i)
      inline_pass(cb, X);
}

static void
one_target_dxvk(VkCommandBuffer cb)
{
   for (unsigned i = 0; i < 4; ++i)
      dxvk_pass_on(cb, X);
}

static void
one_target_in_secondary(VkCommandBuffer cb)
{
   VkCommandBuffer sec = begin_secondary_for_passes();
   one_target(sec);
   end(sec);
   execute(cb, sec);
}

static void
one_target_barriers(VkCommandBuffer cb)
{
   for (unsigned i = 0; i < 4; ++i) {
      inline_pass(cb, X);
      attachment_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   }
}

/* vkd3d-proton binds the state of the next pass before it begins it. */
static void
one_target_bind_first(VkCommandBuffer cb)
{
   for (unsigned i = 0; i < 4; ++i) {
      bind(cb, DYNAMIC);
      begin_pass_with(cb, X, 0, VK_ATTACHMENT_LOAD_OP_LOAD);
      PROC(CmdDraw)(cb, 3, 1, 0, 0);
      end_pass(cb);
   }
}

static void
one_target_objects(VkCommandBuffer cb)
{
   for (unsigned i = 0; i < 4; ++i) {
      begin_render_pass(cb, LOADS, VK_SUBPASS_CONTENTS_INLINE);
      bind_and_draw(cb, ONE_SUBPASS);
      end_render_pass(cb);
   }
}

static void
one_target_then_another(VkCommandBuffer cb)
{
   inline_pass(cb, X);
   inline_pass(cb, X);
   inline_pass(cb, Y);
}

static void
many_targets(VkCommandBuffer cb)
{
   for (unsigned i = 0; i < CHAIN; ++i)
      inline_pass(cb, TARGETS + i);
}

static void
many_targets_dxvk(VkCommandBuffer cb)
{
   for (unsigned i = 0; i < CHAIN; ++i)
      dxvk_pass_on(cb, TARGETS + i);
}

static void
many_targets_in_secondary(VkCommandBuffer cb)
{
   VkCommandBuffer sec = begin_secondary_for_passes();
   many_targets(sec);
   end(sec);
   execute(cb, sec);
}

static void
many_targets_barriers(VkCommandBuffer cb)
{
   for (unsigned i = 0; i < CHAIN; ++i) {
      inline_pass(cb, TARGETS + i);
      memory_barrier(cb);
   }
}

static void
ping_pong(VkCommandBuffer cb)
{
   for (unsigned i = 0; i < 4; ++i)
      inline_pass(cb, i % 2 ? Y : X);
}

static void
medium_target(VkCommandBuffer cb)
{
   inline_pass(cb, MEDIUM_A);
}

/* The next pass is a render, so there is no stream to share. */
static void
medium_then_large(VkCommandBuffer cb)
{
   inline_pass(cb, MEDIUM_A);
   inline_pass(cb, LARGE);
}

static void
medium_targets(VkCommandBuffer cb)
{
   for (unsigned i = 0; i < 4; ++i)
      inline_pass(cb, i % 2 ? MEDIUM_B : MEDIUM_A);
}

static void
compute(VkCommandBuffer cb)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
   PROC(CmdDispatch)(cb, 1, 1, 1);
}

static void
medium_then_compute(VkCommandBuffer cb)
{
   inline_pass(cb, MEDIUM_A);
   compute(cb);
}

static void
compute_then_medium(VkCommandBuffer cb)
{
   compute(cb);
   inline_pass(cb, MEDIUM_A);
}

/* The state of the second pass is bound while the end of the first waits. Each
 * dispatch reads its own. */
static void
state_while_held(VkCommandBuffer cb)
{
   begin_pass(cb, X, 0);
   bind_and_draw_inputs(cb, 5);
   end_pass(cb);

   const struct push_constants push = {{2.0f, 3.0f}, 6};
   memset(&dispatched, 0, sizeof(dispatched));
   bind(cb, DYNAMIC_INPUTS);
   PROC(CmdPushConstants)(
      cb, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
      sizeof(push), &push);
   memory_barrier(cb);
   CHECK(!dispatched.shader);
   begin_pass(cb, Y, 0);
   check_inputs(&dispatched.root, dispatched.params.index_buffer_addr, 5);
   PROC(CmdDrawIndexed)(cb, 3, 1, 0, 0, 0);
   end_pass(cb);
   release_end(cb);
   check_inputs(&dispatched.root, dispatched.params.index_buffer_addr, 6);
}

/* Any other command first ends the pass. */
static void
then_fill_buffer(VkCommandBuffer cb)
{
   inline_pass(cb, X);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   CHECK(cmd->state.fs2cs.end_held);
   PROC(CmdFillBuffer)(cb, buffer, 0, 4, 0);
   CHECK(!cmd->state.fs2cs.end_held && !cmd->vk.defer_cmd);
}

/* A command buffer that is reset while the end of a pass, and a barrier after
 * it, wait. */
static void
reset_while_held(VkCommandBuffer cb)
{
   VkCommandBuffer other = begin_primary();
   inline_pass(other, X);
   memory_barrier(other);
   bind(other, DYNAMIC);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, other);
   CHECK(cmd->state.fs2cs.end_held);
   CHECK(!list_is_empty(&cmd->vk.cmd_queue.cmds));
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(other, &info) == VK_SUCCESS);
   CHECK(!cmd->state.fs2cs.end_held && !cmd->vk.defer_cmd);
   CHECK(list_is_empty(&cmd->vk.cmd_queue.cmds));
   inline_pass(other, X);
   end(other);
}

/* Up to HK_FS2CS_INLINE_BARRIERS_MAX barriers stay in the inline queue without
 * allocating vk.cmd_queue entries, and resetting while only inline barriers are
 * held clears them cleanly. */
static void
inline_barriers_hold_and_replay(VkCommandBuffer cb)
{
   inline_pass(cb, X);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   CHECK(cmd->state.fs2cs.end_held);
   /* Empty barriers are no-ops and must not consume inline slots or allocate
    * vk.cmd_queue. */
   const VkDependencyInfo empty_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   };
   for (unsigned i = 0; i < HK_FS2CS_INLINE_BARRIERS_MAX + 2; ++i)
      PROC(CmdPipelineBarrier2)(cb, &empty_dep);
   CHECK(cmd->state.fs2cs.inline_barrier_count == 0);
   CHECK(!cmd->state.fs2cs.has_cmd_queue_cmds);
   CHECK(!cmd->vk.cmd_queue.ctx);

   for (unsigned i = 0; i < HK_FS2CS_INLINE_BARRIERS_MAX; ++i)
      memory_barrier(cb);
   CHECK(cmd->state.fs2cs.end_held);
   CHECK(cmd->state.fs2cs.inline_barrier_count == HK_FS2CS_INLINE_BARRIERS_MAX);
   CHECK(cmd->state.fs2cs.inline_mem_count == HK_FS2CS_INLINE_BARRIERS_MAX);
   CHECK(!cmd->state.fs2cs.has_cmd_queue_cmds);
   CHECK(!cmd->vk.cmd_queue.ctx || list_is_empty(&cmd->vk.cmd_queue.cmds));
   inline_pass(cb, Y);

   /* Reset while only inline barriers are held (no cmd_queue commands). */
   VkCommandBuffer other = begin_primary();
   inline_pass(other, X);
   memory_barrier(other);
   memory_barrier(other);
   VK_FROM_HANDLE(hk_cmd_buffer, other_cmd, other);
   CHECK(other_cmd->state.fs2cs.end_held);
   CHECK(other_cmd->state.fs2cs.inline_barrier_count == 2);
   CHECK(!other_cmd->state.fs2cs.has_cmd_queue_cmds);
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(other, &info) == VK_SUCCESS);
   CHECK(!other_cmd->state.fs2cs.end_held);
   CHECK(other_cmd->state.fs2cs.inline_barrier_count == 0);
   CHECK(other_cmd->state.fs2cs.inline_mem_count == 0);
   end(other);
}

/* Overflowing HK_FS2CS_INLINE_BARRIERS_MAX spills cleanly into vk.cmd_queue
 * and replays all barriers in order. */
static void
inline_barriers_overflow_to_queue(VkCommandBuffer cb)
{
   inline_pass(cb, X);
   for (unsigned i = 0; i < HK_FS2CS_INLINE_BARRIERS_MAX + 1; ++i)
      memory_barrier(cb);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   CHECK(cmd->state.fs2cs.end_held);
   CHECK(cmd->state.fs2cs.inline_barrier_count == HK_FS2CS_INLINE_BARRIERS_MAX);
   CHECK(cmd->state.fs2cs.has_cmd_queue_cmds);
   CHECK(cmd->vk.cmd_queue.ctx && !list_is_empty(&cmd->vk.cmd_queue.cmds));
   inline_pass(cb, Y);

   /* Per-type overflow (HK_FS2CS_INLINE_IMG_MAX + 1 image barriers in one
    * barrier call) spills cleanly into vk.cmd_queue on a fresh CB. */
   VkCommandBuffer other = begin_primary();
   inline_pass(other, X);
   VkImageMemoryBarrier2 imgs[HK_FS2CS_INLINE_IMG_MAX + 1];
   for (unsigned i = 0; i < ARRAY_SIZE(imgs); ++i) {
      imgs[i] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = images[TARGETS + i],
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
   }
   PROC(CmdPipelineBarrier2)(other,
                             &(VkDependencyInfo){
                                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                .imageMemoryBarrierCount = ARRAY_SIZE(imgs),
                                .pImageMemoryBarriers = imgs,
                             });
   VK_FROM_HANDLE(hk_cmd_buffer, other_cmd, other);
   CHECK(other_cmd->state.fs2cs.end_held);
   CHECK(other_cmd->state.fs2cs.inline_barrier_count == 0);
   CHECK(other_cmd->state.fs2cs.has_cmd_queue_cmds);
   CHECK(other_cmd->vk.cmd_queue.ctx &&
         !list_is_empty(&other_cmd->vk.cmd_queue.cmds));
   end(other);
}

/* Once a deferred state command enters vk.cmd_queue, subsequent barriers must
 * also enqueue into vk.cmd_queue rather than leapfrogging ahead into the
 * inline barrier array. */
static void
inline_barrier_then_state_then_barrier(VkCommandBuffer cb)
{
   inline_pass(cb, X);
   memory_barrier(cb);
   bind(cb, DYNAMIC);
   memory_barrier(cb);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   CHECK(cmd->state.fs2cs.end_held);
   CHECK(cmd->state.fs2cs.inline_barrier_count == 1);
   CHECK(cmd->state.fs2cs.has_cmd_queue_cmds);
   CHECK(cmd->vk.cmd_queue.ctx && !list_is_empty(&cmd->vk.cmd_queue.cmds));

   begin_pass_with(cb, Y, 0, VK_ATTACHMENT_LOAD_OP_LOAD);
   PROC(CmdDraw)(cb, 3, 1, 0, 0);
   end_pass(cb);
}

/* vk_common_CmdEndRenderPass2 merges the final subpass external dependency and
 * finalLayout image transition into a single combined CmdPipelineBarrier2. */
static void
render_pass_end_merged_barrier(VkCommandBuffer cb)
{
   const VkAttachmentDescription2 att = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
      .format = FORMAT,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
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
   const VkSubpassDependency2 ext_dep = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2,
      .srcSubpass = 0,
      .dstSubpass = VK_SUBPASS_EXTERNAL,
      .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   };
   const VkRenderPassCreateInfo2 rp_info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
      .attachmentCount = 1,
      .pAttachments = &att,
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = 1,
      .pDependencies = &ext_dep,
   };
   VkRenderPass rp;
   CHECK(PROC(CreateRenderPass2)(device, &rp_info, NULL, &rp) == VK_SUCCESS);

   const VkFramebufferCreateInfo fb_info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp,
      .attachmentCount = 1,
      .pAttachments = &views[X],
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(PROC(CreateFramebuffer)(device, &fb_info, NULL, &fb) == VK_SUCCESS);

   VkCommandBuffer other = begin_primary();
   const VkImageMemoryBarrier2 to_att = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = images[X],
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   PROC(CmdPipelineBarrier2)(other,
                             &(VkDependencyInfo){
                                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                .imageMemoryBarrierCount = 1,
                                .pImageMemoryBarriers = &to_att,
                             });

   const VkRenderPassBeginInfo begin_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp,
      .framebuffer = fb,
      .renderArea.extent = {SIZE, SIZE},
   };
   const VkSubpassBeginInfo sub_begin = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO,
      .contents = VK_SUBPASS_CONTENTS_INLINE,
   };
   const VkSubpassEndInfo sub_end = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO,
   };
   PROC(CmdBeginRenderPass2)(other, &begin_rp, &sub_begin);
   bind_and_draw(other, ONE_SUBPASS);
   PROC(CmdEndRenderPass2)(other, &sub_end);

   VK_FROM_HANDLE(hk_cmd_buffer, cmd, other);
   CHECK(cmd->state.fs2cs.end_held);
   CHECK(cmd->state.fs2cs.inline_barrier_count == 1);
   CHECK(cmd->state.fs2cs.inline_barriers[0].mem_cnt == 1);
   CHECK(cmd->state.fs2cs.inline_barriers[0].img_cnt == 1);
   CHECK((cmd->state.fs2cs.inline_rp_mask & 1u) != 0);
   CHECK(!cmd->state.fs2cs.has_cmd_queue_cmds);
   CHECK(!cmd->vk.cmd_queue.ctx || list_is_empty(&cmd->vk.cmd_queue.cmds));

   end(other);
   PROC(DestroyFramebuffer)(device, fb, NULL);
   PROC(DestroyRenderPass)(device, rp, NULL);
}

static VkShaderModule
shader_module(const uint32_t *code, size_t size);
static VkDeviceMemory
allocate_memory(const VkMemoryRequirements *req, bool address);

/* Multiview render pass with sparse viewMask (views 1 and 3 only, skipping
 * views 0 and 2) plus non-multiview render pass begin/end transition test. */
static void
multiview_render_pass_sparse_mask(VkCommandBuffer cb)
{
   const VkImageCreateInfo img_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 4,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage mv_img;
   CHECK(PROC(CreateImage)(device, &img_info, NULL, &mv_img) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, mv_img, &req);
   VkDeviceMemory mv_mem = allocate_memory(&req, false);
   CHECK(PROC(BindImageMemory)(device, mv_img, mv_mem, 0) == VK_SUCCESS);

   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = mv_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
      .format = FORMAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 4},
   };
   VkImageView mv_view;
   CHECK(PROC(CreateImageView)(device, &view_info, NULL, &mv_view) ==
         VK_SUCCESS);

   const VkAttachmentDescription2 att = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
      .format = FORMAT,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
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
      .viewMask = 0b1010u,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ref,
   };
   const VkSubpassDependency2 ext_dep = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2,
      .srcSubpass = 0,
      .dstSubpass = VK_SUBPASS_EXTERNAL,
      .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   };
   const VkRenderPassCreateInfo2 rp_info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
      .attachmentCount = 1,
      .pAttachments = &att,
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = 1,
      .pDependencies = &ext_dep,
   };
   VkRenderPass mv_rp;
   CHECK(PROC(CreateRenderPass2)(device, &rp_info, NULL, &mv_rp) ==
         VK_SUCCESS);

   const VkFramebufferCreateInfo fb_info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = mv_rp,
      .attachmentCount = 1,
      .pAttachments = &mv_view,
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
   };
   VkFramebuffer mv_fb;
   CHECK(PROC(CreateFramebuffer)(device, &fb_info, NULL, &mv_fb) ==
         VK_SUCCESS);

   VkShaderModule mv_vs =
      shader_module(hk_fs2cs_order_vert, sizeof(hk_fs2cs_order_vert));
   VkShaderModule mv_fs =
      shader_module(hk_fs2cs_order_frag, sizeof(hk_fs2cs_order_frag));
   const VkPipelineShaderStageCreateInfo mv_stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = mv_vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = mv_fs,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo mv_vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo mv_ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkPipelineViewportStateCreateInfo mv_vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
   };
   const VkPipelineRasterizationStateCreateInfo mv_rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo mv_ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState mv_blend = {
      .colorWriteMask = 0xf,
   };
   const VkPipelineColorBlendStateCreateInfo mv_cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &mv_blend,
   };
   const VkDynamicState mv_dyn_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
      VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
   };
   const VkPipelineDynamicStateCreateInfo mv_dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(mv_dyn_states),
      .pDynamicStates = mv_dyn_states,
   };
   const VkGraphicsPipelineCreateInfo mv_pipe_info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = ARRAY_SIZE(mv_stages),
      .pStages = mv_stages,
      .pVertexInputState = &mv_vi,
      .pInputAssemblyState = &mv_ia,
      .pViewportState = &mv_vp,
      .pRasterizationState = &mv_rs,
      .pMultisampleState = &mv_ms,
      .pColorBlendState = &mv_cb,
      .pDynamicState = &mv_dyn,
      .layout = layout,
      .renderPass = mv_rp,
      .subpass = 0,
   };
   VkPipeline mv_pipe;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &mv_pipe_info,
                                       NULL, &mv_pipe) == VK_SUCCESS);

   VkCommandBuffer other = begin_primary();
   const VkClearValue clear = {0};
   const VkRenderPassBeginInfo begin_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = mv_rp,
      .framebuffer = mv_fb,
      .renderArea.extent = {SIZE, SIZE},
      .clearValueCount = 1,
      .pClearValues = &clear,
   };
   const VkSubpassBeginInfo sub_begin = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO,
      .contents = VK_SUBPASS_CONTENTS_INLINE,
   };
   const VkSubpassEndInfo sub_end = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   PROC(CmdBeginRenderPass2)(other, &begin_rp, &sub_begin);
   PROC(CmdBindPipeline)(other, VK_PIPELINE_BIND_POINT_GRAPHICS, mv_pipe);
   PROC(CmdSetViewportWithCount)(other, 1, &viewport);
   PROC(CmdSetScissorWithCount)(other, 1, &scissor);
   PROC(CmdBindDescriptorSets)(other, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                               0, 1, &set, 0, NULL);
   PROC(CmdDraw)(other, 3, 1, 0, 0);
   PROC(CmdEndRenderPass2)(other, &sub_end);
   end(other);
   VK_FROM_HANDLE(hk_cmd_buffer, mv_cmd, other);
   uint32_t mv_vdm_draws = 0;
   list_for_each_entry(struct hk_cs, cs, &mv_cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         mv_vdm_draws += cs->stats.cmds;
   }
   CHECK(mv_vdm_draws >= 1);

   PROC(DestroyPipeline)(device, mv_pipe, NULL);
   PROC(DestroyShaderModule)(device, mv_vs, NULL);
   PROC(DestroyShaderModule)(device, mv_fs, NULL);
   PROC(DestroyFramebuffer)(device, mv_fb, NULL);
   PROC(DestroyRenderPass)(device, mv_rp, NULL);
   PROC(DestroyImageView)(device, mv_view, NULL);
   PROC(DestroyImage)(device, mv_img, NULL);
   PROC(FreeMemory)(device, mv_mem, NULL);
}

/* Pre-screen in hk_fs2cs_hold_end(): when only a pending_clear (no deferred
 * draw) is present and Pass A cannot carry it (e.g. color_att[0] carries an
 * initial layout transition), hk_fs2cs_hold_end() declines immediately rather
 * than holding and releasing later; conversely an eligible clear holds and
 * carries across an inline color->color barrier into the next pass. */
static void
ineligible_pending_clear_no_hold(VkCommandBuffer cb)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const VkClearAttachment clear_att = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .colorAttachment = 0,
   };
   const VkClearRect clear_rect = {
      .rect = {.extent = {SIZE / 2, SIZE / 2}},
      .baseArrayLayer = 0,
      .layerCount = 1,
   };

   /* Ineligible pending_clear: VkRenderingAttachmentInitialLayoutInfoMESA sets
    * render->color_att[0].initial_transition = true while pending_clear is
    * deferred through end_pass(), exercising the pre-screen directly. */
   VkCommandBuffer other = begin_primary();
   VK_FROM_HANDLE(hk_cmd_buffer, other_cmd, other);
   const VkRenderingAttachmentInitialLayoutInfoMESA init_layout = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INITIAL_LAYOUT_INFO_MESA,
      .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkRenderingAttachmentInfo init_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = &init_layout,
      .imageView = views[X],
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo init_ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &init_att,
   };
   PROC(CmdBeginRendering)(other, &init_ri);
   PROC(CmdClearAttachments)(other, 1, &clear_att, 1, &clear_rect);
   CHECK(other_cmd->state.fs2cs.pending_clear &&
         !other_cmd->state.fs2cs.pending);
   CHECK(other_cmd->state.gfx.render.color_att[0].initial_transition);
   end_pass(other);
   CHECK(!other_cmd->state.fs2cs.end_held);
   CHECK(!other_cmd->state.fs2cs.pending_clear);
   end(other);

   /* Eligible pending_clear: holds end, stores color->color barrier inline,
    * and carries cleanly into the following pass on the same target. */
   begin_pass_with(cb, Y, 0, VK_ATTACHMENT_LOAD_OP_LOAD);
   PROC(CmdClearAttachments)(cb, 1, &clear_att, 1, &clear_rect);
   CHECK(cmd->state.fs2cs.pending_clear && !cmd->state.fs2cs.pending);
   end_pass(cb);
   CHECK(cmd->state.fs2cs.end_held);
   attachment_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   CHECK(cmd->state.fs2cs.inline_barrier_count == 1);
   CHECK(!cmd->state.fs2cs.has_cmd_queue_cmds);
   begin_pass_with(cb, Y, 0, VK_ATTACHMENT_LOAD_OP_LOAD);
   bind_and_draw(cb, DYNAMIC);
   end_pass(cb);
}

/* How many draws ran as a dispatch is up to the chip. */
#define ANY UINT32_MAX

struct test {
   const char *name;
   void (*record)(VkCommandBuffer cb);
   /* Passes that run as a dispatch, and draws in renders. */
   uint32_t dispatches, draws;
   /* In how many renders and compute streams, if not 0. */
   uint32_t renders, streams;
   /* Where a pass on its own has a lower limit
    * (hk_fs2cs_max_pixels_for_stream()), the passes that ran as a dispatch
    * elsewhere are renders. */
   bool cold;
   /* On M1 and M2, if not the same. */
   bool agx2_differs;
   uint32_t agx2_dispatches;
   const bool *needs;
   /* The driver adds draws of its own. */
   bool more_draws;
   /* The images have contents. The driver does not load what a transition from
    * VK_IMAGE_LAYOUT_UNDEFINED discarded (hk_undef_contents.h). */
   bool loads;
};

static const struct test tests[] = {
   {"DXVK pass", dxvk_pass, 1, 0},
   {"DXVK pass, clear and 6 vertices", dxvk_clear_quad, 1, 0},
   {"DXVK pass, descriptor buffers bound again", dxvk_descriptor_buffer, 1, 0,
    .needs = &descriptor_buffer},
   {"two DXVK passes", dxvk_two_passes, 2, 0},
   {"DXVK pass, then an inline pass", then_inline_pass, 2, 0},
   {"DXVK pass, then an inline render", then_inline_render, 1, 2},
   {"a secondary in two passes", reused_in_two_passes, 2, 0},
   {"a secondary in two primaries", reused_in_two_primaries, 2, 0},
   {"empty secondary, draw", draw_after_empty_secondary, 1, 0},
   {"draw, empty secondary", draw_before_empty_secondary, 1, 0},
   {"draw in the second vkCmdExecuteCommands", draw_in_second_execute, 1, 0},
   {"empty scissor after the draw", scissor_after_draw, 1, 0},
   {"inline draw in a pass for both", inline_draw_in_mixed_pass, 1, 0},
   {"the same inputs as an inline pass", same_inputs_as_inline, 2, 0},
   {"render pass object", render_pass_object, 1, 0},
   {"second subpass for secondaries", second_subpass, 1, 2},
   {"passes begun in a secondary", pass_in_secondary, 2, 0},

   {"two draws", two_draws, 0, 2},
   {"two secondaries with a draw", two_secondaries, 0, 2},
   {"two secondaries with inputs", two_secondaries_with_inputs, 0, 2},
   {"failed dispatch", failed_dispatch, 0, 1},
   {"two vkCmdExecuteCommands with a draw", two_executes, 0, 2},
   {"draw in the first vkCmdExecuteCommands", draw_in_first_execute, 0, 1},
   {"pass for both", mixed_pass, 0, 1},
   {"pass for both, inline draw after", mixed_pass_inline_draw, 0, 2},
   {"render pass object for both", mixed_render_pass_object, 0, 1},
   {"second subpass for both", mixed_second_subpass, 0, 3},
   {"suspended and resumed", suspended_pass, 0, 2},
   {"two instances", two_instances, 0, 1},
   {"large target", large_target, 0, 1},
   {"clear after the draw", clear_after_draw, 0, 1, .more_draws = true},
   {"timestamp after the draw", timestamp_after_draw, 0, 1},
   {"occlusion query", occlusion_query, 0, 1},
   {"primitives generated query, inline pass", primitives_query, 0, 1},
   {"conditional rendering", predicate, 0, 1, .needs = &conditional_rendering},
   {"load of a compressed target", load_compressed, ANY, 1,
    .agx2_differs = true, .agx2_dispatches = 0, .loads = true},

   {"4 passes on a target", one_target, 0, 4, .renders = 1, .loads = true},
   {"4 DXVK passes on a target", one_target_dxvk, 0, 4, .renders = 1,
    .loads = true},
   {"4 passes on a target, in a secondary", one_target_in_secondary, 0, 4,
    .renders = 1, .loads = true},
   {"4 passes on a target, barriers", one_target_barriers, 0, 4, .renders = 1,
    .loads = true},
   {"4 passes on a target, state bound first", one_target_bind_first, 0, 4,
    .renders = 1, .loads = true},
   {"4 render pass objects on a target", one_target_objects, 0, 4,
    .renders = 1, .loads = true},
   {"2 passes on a target, 1 on another", one_target_then_another, 1, 2,
    .renders = 1, .loads = true},
   {"16 targets", many_targets, CHAIN, 0, .streams = 1, .loads = true},
   {"16 targets, DXVK", many_targets_dxvk, CHAIN, 0, .streams = 1,
    .loads = true},
   {"16 targets, in a secondary", many_targets_in_secondary, CHAIN, 0,
    .streams = 1, .loads = true},
   {"16 targets, barriers", many_targets_barriers, CHAIN, 0, .streams = 1,
    .loads = true},
   {"two targets in turn", ping_pong, 4, 0, .streams = 1, .loads = true},
   {"medium target", medium_target, 1, 0, .cold = true, .loads = true},
   {"medium target, then a large one", medium_then_large, 1, 1, .cold = true,
    .loads = true},
   {"medium targets in turn", medium_targets, 4, 0, .streams = 1,
    .loads = true},
   {"medium target, then compute", medium_then_compute, 1, 0, .loads = true},
   {"compute, then a medium target", compute_then_medium, 1, 0, .streams = 1,
    .loads = true},
   {"state bound after a pass", state_while_held, 2, 0},
   {"pass, then a buffer fill", then_fill_buffer, 1, 0, .loads = true},
   {"command buffer reset after a pass", reset_while_held, 1, 0},
   {"inline barriers hold and replay", inline_barriers_hold_and_replay, 2, 0,
    .streams = 1, .loads = true},
   {"inline barriers overflow to queue", inline_barriers_overflow_to_queue, 3,
    0, .streams = 1, .loads = true},
   {"inline barrier, state, then barrier",
    inline_barrier_then_state_then_barrier, 2, 0, .streams = 1, .loads = true},
   {"render pass end merged barrier", render_pass_end_merged_barrier, 1, 0,
    .loads = true},
   {"multiview render pass sparse mask", multiview_render_pass_sparse_mask, 0,
    0, .loads = true},
   {"ineligible pending clear skips hold", ineligible_pending_clear_no_hold, 1,
    0, .more_draws = true, .loads = true},
};

/* With the nestedCommandBuffer feature. */
static const struct test nested_tests[] = {
   {"nested secondary", nested_secondary, 0, 1},
   {"nestedCommandBuffer enabled", dxvk_pass, 0, 1},
};

static bool failed;

static void
check(const struct test *t)
{
   if (t->needs && !*t->needs) {
      printf("skip %-44s not on this chip\n", t->name);
      return;
   }

   VkCommandBuffer cb = begin_primary();
   for (enum image i = 0; i < NUM_IMAGES; ++i) {
      const VkImageMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout =
            t->loads ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = images[i],
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      PROC(CmdPipelineBarrier2)(cb,
                                &(VkDependencyInfo){
                                   .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                   .imageMemoryBarrierCount = 1,
                                   .pImageMemoryBarriers = &barrier,
                                });
   }

   const struct hk_fs2cs_stats before = dev->fs2cs.stats;
   t->record(cb);
   const VkResult result = PROC(EndCommandBuffer)(cb);
   const struct hk_fs2cs_stats after = dev->fs2cs.stats;

   const uint32_t dispatches = after.hits - before.hits;
   uint32_t draws = 0, renders = 0, streams = 0;
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         draws += cs->stats.cmds;
      renders += cs->type == HK_CS_VDM;
      streams += cs->type == HK_CS_CDM && (cs->sync.kind & HK_SYNC_GFX);
   }

   uint32_t expected = t->agx2_differs && agx_chip_is_agx2(dev->dev.chip)
                          ? t->agx2_dispatches
                          : t->dispatches;
   uint32_t expected_draws = t->draws;
   if (t->cold && hk_fs2cs_max_pixels_for_stream(dev->dev.chip, false) <
                     hk_fs2cs_max_pixels_for_stream(dev->dev.chip, true)) {
      expected_draws += expected;
      expected = 0;
   }
   bool ok;
   if (expected == ANY)
      ok = dispatches + draws == expected_draws;
   else
      ok = dispatches == expected &&
           (t->more_draws ? draws >= expected_draws : draws == expected_draws);
   ok &= !t->renders || renders == t->renders;
   ok &= !t->streams || streams == t->streams;
   ok &= result == VK_SUCCESS;
   printf("%s %-44s %u dispatches, %u draws, %u renders, %u streams",
          ok ? "ok  " : "FAIL", t->name, dispatches, draws, renders, streams);
   if (!ok) {
      if (expected != ANY)
         printf(", expected %u and %u", expected, expected_draws);
      if (t->renders || t->streams)
         printf(" in %u and %u", t->renders, t->streams);
      if (result != VK_SUCCESS)
         printf(", vkEndCommandBuffer returned %d", result);
      for (unsigned i = 0; i < HK_FS2CS_REFUSE_COUNT; ++i) {
         if (after.refusals[i] != before.refusals[i])
            printf(", refusal %u", i);
      }
      failed = true;
   }
   printf("\n");
   CHECK(PROC(ResetCommandPool)(device, pool,
                                VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) ==
         VK_SUCCESS);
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

static VkPipeline
create_pipeline(VkShaderModule vs, VkShaderModule fs, enum pipeline pipeline)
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
   const VkVertexInputBindingDescription binding = {.stride = 8};
   const VkVertexInputAttributeDescription attribute = {
      .format = VK_FORMAT_R32G32_SFLOAT,
   };
   const bool inputs = pipeline == DYNAMIC_INPUTS;
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = inputs,
      .pVertexBindingDescriptions = &binding,
      .vertexAttributeDescriptionCount = inputs,
      .pVertexAttributeDescriptions = &attribute,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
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
   const VkDynamicState dynamic[] = {
      VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
      VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
   };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(dynamic),
      .pDynamicStates = dynamic,
   };
   const VkFormat format = FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const bool object = pipeline >= ONE_SUBPASS;
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = object ? NULL : &rendering,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
      .layout = layout,
      .renderPass =
         object ? render_passes[pipeline != ONE_SUBPASS] : VK_NULL_HANDLE,
      .subpass = pipeline == SUBPASS_1,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
}

static void
create_compute_pipeline(void)
{
   VkShaderModule module =
      shader_module(hk_fs2cs_secondary_comp, sizeof(hk_fs2cs_secondary_comp));
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = module,
            .pName = "main",
         },
      .layout = layout,
   };
   CHECK(PROC(CreateComputePipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                      &compute_pipeline) == VK_SUCCESS);
   PROC(DestroyShaderModule)(device, module, NULL);
}

/* Each subpass clears, or loads, and writes an attachment of its own. */
static void
create_render_pass(unsigned object)
{
   const uint32_t count = object == 1 ? 2 : 1;
   VkAttachmentDescription2 atts[2];
   VkAttachmentReference2 refs[2];
   VkSubpassDescription2 subpasses[2];
   for (uint32_t i = 0; i < count; ++i) {
      atts[i] = (VkAttachmentDescription2){
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = FORMAT,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = object == LOADS ? VK_ATTACHMENT_LOAD_OP_LOAD
                                   : VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
         .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      refs[i] = (VkAttachmentReference2){
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
         .attachment = i,
         .layout = VK_IMAGE_LAYOUT_GENERAL,
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      };
      subpasses[i] = (VkSubpassDescription2){
         .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = 1,
         .pColorAttachments = &refs[i],
      };
   }
   const VkRenderPassCreateInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
      .attachmentCount = count,
      .pAttachments = atts,
      .subpassCount = count,
      .pSubpasses = subpasses,
   };
   CHECK(PROC(CreateRenderPass2)(device, &info, NULL,
                                 &render_passes[object]) == VK_SUCCESS);
   const VkImageView targets[2] = {views[X], views[Y]};
   const VkFramebufferCreateInfo fb = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = render_passes[object],
      .attachmentCount = count,
      .pAttachments = targets,
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
   };
   CHECK(PROC(CreateFramebuffer)(device, &fb, NULL,
                                 &framebuffers[object]) == VK_SUCCESS);
}

static VkDeviceMemory
allocate_memory(const VkMemoryRequirements *req, bool address)
{
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = address ? &flags : NULL,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &info, NULL, &memory) == VK_SUCCESS);
   return memory;
}

static void
create_images(void)
{
   for (enum image i = 0; i < NUM_IMAGES; ++i) {
      const VkImageCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = FORMAT,
         .extent = {image_size(i), image_size(i), 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                  (i == COMPRESSIBLE ? 0 : VK_IMAGE_USAGE_STORAGE_BIT),
      };
      CHECK(PROC(CreateImage)(device, &info, NULL, &images[i]) == VK_SUCCESS);
      VkMemoryRequirements req;
      PROC(GetImageMemoryRequirements)(device, images[i], &req);
      image_memory[i] = allocate_memory(&req, false);
      CHECK(PROC(BindImageMemory)(device, images[i], image_memory[i], 0) ==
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
}

/* The set samples SOURCE. */
static void
create_set(void)
{
   const VkSamplerCreateInfo sampler_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
   };
   CHECK(PROC(CreateSampler)(device, &sampler_info, NULL, &sampler) ==
         VK_SUCCESS);
   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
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
   const VkPushConstantRange push = {
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .size = sizeof(struct push_constants),
   };
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkDescriptorPoolSize pool_size = {
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
   const VkDescriptorPoolCreateInfo set_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   CHECK(PROC(CreateDescriptorPool)(device, &set_pool_info, NULL, &set_pool) ==
         VK_SUCCESS);
   const VkDescriptorSetAllocateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = set_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(PROC(AllocateDescriptorSets)(device, &set_info, &set) == VK_SUCCESS);
   const VkDescriptorImageInfo image_info = {
      .sampler = sampler,
      .imageView = views[SOURCE],
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &image_info,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);
}

/* The predicate, vertices, indices, and a descriptor buffer that nothing
 * reads. */
static void
create_buffer(void)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4096,
      .usage =
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
         VK_BUFFER_USAGE_TRANSFER_DST_BIT |
         (conditional_rendering ? VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT
                                : 0) |
         (descriptor_buffer ? VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT
                            : 0),
   };
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   buffer_memory = allocate_memory(&req, true);
   CHECK(PROC(BindBufferMemory)(device, buffer, buffer_memory, 0) ==
         VK_SUCCESS);
}

static VkQueryPool
create_query_pool(VkQueryType type)
{
   const VkQueryPoolCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = type,
      .queryCount = 1,
   };
   VkQueryPool p;
   CHECK(PROC(CreateQueryPool)(device, &info, NULL, &p) == VK_SUCCESS);
   return p;
}

static void
run(VkInstance instance, PFN_vkGetInstanceProcAddr gipa, VkPhysicalDevice pdev,
    const struct test *list, unsigned count)
{
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const char *extensions[5] = {
      VK_KHR_MAINTENANCE_7_EXTENSION_NAME,
      VK_EXT_PRIMITIVES_GENERATED_QUERY_EXTENSION_NAME,
   };
   unsigned extension_count = 2;
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .multiview = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f11,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f12,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT generated = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT,
      .pNext = &f13,
      .primitivesGeneratedQuery = VK_TRUE,
   };
   VkPhysicalDeviceMaintenance7FeaturesKHR maintenance7 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR,
      .pNext = &generated,
      .maintenance7 = VK_TRUE,
   };
   void *features = &maintenance7;
   VkPhysicalDeviceConditionalRenderingFeaturesEXT conditional = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
      .conditionalRendering = VK_TRUE,
      .inheritedConditionalRendering = VK_TRUE,
   };
   if (conditional_rendering) {
      extensions[extension_count++] =
         VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME;
      conditional.pNext = features;
      features = &conditional;
   }
   VkPhysicalDeviceDescriptorBufferFeaturesEXT descriptor = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
      .descriptorBuffer = VK_TRUE,
   };
   if (descriptor_buffer) {
      extensions[extension_count++] = VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME;
      descriptor.pNext = features;
      features = &descriptor;
   }
   VkPhysicalDeviceNestedCommandBufferFeaturesEXT nested = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT,
      .nestedCommandBuffer = VK_TRUE,
      .nestedCommandBufferRendering = VK_TRUE,
   };
   if (nested_command_buffer) {
      extensions[extension_count++] =
         VK_EXT_NESTED_COMMAND_BUFFER_EXTENSION_NAME;
      nested.pNext = features;
      features = &nested;
   }
   const VkPhysicalDeviceFeatures2 f10 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = features,
      .features.inheritedQueries = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f10,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = extension_count,
      .ppEnabledExtensionNames = extensions,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   CHECK(hk_fs2cs_stats_enabled());

   create_images();
   create_set();
   create_buffer();
   for (unsigned i = 0; i < ARRAY_SIZE(render_passes); ++i)
      create_render_pass(i);
   create_compute_pipeline();
   VkShaderModule vs =
      shader_module(hk_fs2cs_order_vert, sizeof(hk_fs2cs_order_vert));
   VkShaderModule fs =
      shader_module(hk_fs2cs_order_frag, sizeof(hk_fs2cs_order_frag));
   VkShaderModule inputs_vs =
      shader_module(hk_fs2cs_secondary_vert, sizeof(hk_fs2cs_secondary_vert));
   VkShaderModule inputs_fs =
      shader_module(hk_fs2cs_secondary_frag, sizeof(hk_fs2cs_secondary_frag));
   for (enum pipeline i = 0; i < NUM_PIPELINES; ++i) {
      const bool inputs = i == DYNAMIC_INPUTS;
      pipelines[i] =
         create_pipeline(inputs ? inputs_vs : vs, inputs ? inputs_fs : fs, i);
   }
   occlusion_pool = create_query_pool(VK_QUERY_TYPE_OCCLUSION);
   timestamp_pool = create_query_pool(VK_QUERY_TYPE_TIMESTAMP);
   primitives_pool = create_query_pool(VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT);
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   printf("%s\n", agx_chip_name(dev->dev.chip));
   for (unsigned i = 0; i < count; ++i)
      check(&list[i]);

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyQueryPool)(device, occlusion_pool, NULL);
   PROC(DestroyQueryPool)(device, timestamp_pool, NULL);
   PROC(DestroyQueryPool)(device, primitives_pool, NULL);
   for (enum pipeline i = 0; i < NUM_PIPELINES; ++i)
      PROC(DestroyPipeline)(device, pipelines[i], NULL);
   PROC(DestroyPipeline)(device, compute_pipeline, NULL);
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyShaderModule)(device, fs, NULL);
   PROC(DestroyShaderModule)(device, inputs_vs, NULL);
   PROC(DestroyShaderModule)(device, inputs_fs, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(render_passes); ++i) {
      PROC(DestroyFramebuffer)(device, framebuffers[i], NULL);
      PROC(DestroyRenderPass)(device, render_passes[i], NULL);
   }
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroySampler)(device, sampler, NULL);
   for (enum image i = 0; i < NUM_IMAGES; ++i) {
      PROC(DestroyImageView)(device, views[i], NULL);
      PROC(DestroyImage)(device, images[i], NULL);
      PROC(FreeMemory)(device, image_memory[i], NULL);
   }
   IPROC(DestroyDevice)(device, NULL);
}

static bool
has_extension(const VkExtensionProperties *props, uint32_t count,
              const char *name)
{
   for (uint32_t i = 0; i < count; ++i) {
      if (!strcmp(props[i].extensionName, name))
         return true;
   }
   return false;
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
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   VkExtensionProperties props[512];
   count = ARRAY_SIZE(props);
   CHECK(IPROC(EnumerateDeviceExtensionProperties)(pdev, NULL, &count, props) ==
         VK_SUCCESS);
   conditional_rendering =
      has_extension(props, count, VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME);
   descriptor_buffer =
      has_extension(props, count, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);

   run(instance, gipa, pdev, tests, ARRAY_SIZE(tests));
   nested_command_buffer = true;
   run(instance, gipa, pdev, nested_tests, ARRAY_SIZE(nested_tests));

   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
