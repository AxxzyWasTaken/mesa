/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Which compute work a dependency on graphics stages orders (run under the
 * no-op DRM shim, one run per chip).
 *
 * VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT includes the stages DRAW_INDIRECT and
 * CONDITIONAL_RENDERING. An indirect dispatch reads its arguments in the first,
 * and a dispatch under a predicate reads the predicate in the second. So after
 * a barrier to ALL_GRAPHICS both wait for the render, dispatch or copy before
 * it. Any other dispatch reads nothing in these stages. The barrier's second
 * scope has it too, as COMPUTE_SHADER comes after DRAW_INDIRECT, but the driver
 * lets it overlap on purpose (HK_SYNC_GFX_INDIRECT).
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"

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

/* The shaders were compiled with
 * glslangValidator -V --target-env vulkan1.3 -g0 -x.
 *
 * void main() {
 *    gl_Position = vec4(gl_VertexIndex & 1, gl_VertexIndex >> 1, 0, 1);
 * } */
static const uint32_t vertex_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x0000001e, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000000,
   0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000011, 0x00030047,
   0x0000000b, 0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b,
   0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000001,
   0x00050048, 0x0000000b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048,
   0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000011,
   0x0000000b, 0x0000002a, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
   0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
   0x00000006, 0x00000004, 0x00040015, 0x00000008, 0x00000020, 0x00000000,
   0x0004002b, 0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a,
   0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006,
   0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b,
   0x0004003b, 0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e,
   0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000,
   0x00040020, 0x00000010, 0x00000001, 0x0000000e, 0x0004003b, 0x00000010,
   0x00000011, 0x00000001, 0x0004002b, 0x0000000e, 0x00000013, 0x00000001,
   0x0004002b, 0x00000006, 0x00000019, 0x00000000, 0x0004002b, 0x00000006,
   0x0000001a, 0x3f800000, 0x00040020, 0x0000001c, 0x00000003, 0x00000007,
   0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
   0x00000005, 0x0004003d, 0x0000000e, 0x00000012, 0x00000011, 0x000500c7,
   0x0000000e, 0x00000014, 0x00000012, 0x00000013, 0x0004006f, 0x00000006,
   0x00000015, 0x00000014, 0x0004003d, 0x0000000e, 0x00000016, 0x00000011,
   0x000500c3, 0x0000000e, 0x00000017, 0x00000016, 0x00000013, 0x0004006f,
   0x00000006, 0x00000018, 0x00000017, 0x00070050, 0x00000007, 0x0000001b,
   0x00000015, 0x00000018, 0x00000019, 0x0000001a, 0x00050041, 0x0000001c,
   0x0000001d, 0x0000000d, 0x0000000f, 0x0003003e, 0x0000001d, 0x0000001b,
   0x000100fd, 0x00010038,
};

/* The fragment shader and the compute shader:
 *
 * layout(buffer_reference, std430) buffer Words { uint v[]; };
 * layout(push_constant) uniform Push { Words words; };
 * void main() { words.v[0] = 1; } */
static const uint32_t fragment_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x00000015, 0x00000000, 0x00020011,
   0x00000001, 0x00020011, 0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47,
   0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001,
   0x0006000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c,
   0x00030010, 0x00000004, 0x00000007, 0x00030047, 0x00000007, 0x00000002,
   0x00050048, 0x00000007, 0x00000000, 0x00000023, 0x00000000, 0x00040047,
   0x00000009, 0x00000006, 0x00000004, 0x00030047, 0x0000000a, 0x00000002,
   0x00050048, 0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00020013,
   0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030027, 0x00000006,
   0x000014e5, 0x0003001e, 0x00000007, 0x00000006, 0x00040015, 0x00000008,
   0x00000020, 0x00000000, 0x0003001d, 0x00000009, 0x00000008, 0x0003001e,
   0x0000000a, 0x00000009, 0x00040020, 0x00000006, 0x000014e5, 0x0000000a,
   0x00040020, 0x0000000b, 0x00000009, 0x00000007, 0x0004003b, 0x0000000b,
   0x0000000c, 0x00000009, 0x00040015, 0x0000000d, 0x00000020, 0x00000001,
   0x0004002b, 0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f,
   0x00000009, 0x00000006, 0x0004002b, 0x00000008, 0x00000012, 0x00000001,
   0x00040020, 0x00000013, 0x000014e5, 0x00000008, 0x00050036, 0x00000002,
   0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041,
   0x0000000f, 0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000006,
   0x00000011, 0x00000010, 0x00060041, 0x00000013, 0x00000014, 0x00000011,
   0x0000000e, 0x0000000e, 0x0005003e, 0x00000014, 0x00000012, 0x00000002,
   0x00000004, 0x000100fd, 0x00010038,
};

static const uint32_t compute_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x00000015, 0x00000000, 0x00020011,
   0x00000001, 0x00020011, 0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47,
   0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001,
   0x0006000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c,
   0x00060010, 0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001,
   0x00030047, 0x00000007, 0x00000002, 0x00050048, 0x00000007, 0x00000000,
   0x00000023, 0x00000000, 0x00040047, 0x00000009, 0x00000006, 0x00000004,
   0x00030047, 0x0000000a, 0x00000002, 0x00050048, 0x0000000a, 0x00000000,
   0x00000023, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
   0x00000002, 0x00030027, 0x00000006, 0x000014e5, 0x0003001e, 0x00000007,
   0x00000006, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0003001d,
   0x00000009, 0x00000008, 0x0003001e, 0x0000000a, 0x00000009, 0x00040020,
   0x00000006, 0x000014e5, 0x0000000a, 0x00040020, 0x0000000b, 0x00000009,
   0x00000007, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000009, 0x00040015,
   0x0000000d, 0x00000020, 0x00000001, 0x0004002b, 0x0000000d, 0x0000000e,
   0x00000000, 0x00040020, 0x0000000f, 0x00000009, 0x00000006, 0x0004002b,
   0x00000008, 0x00000012, 0x00000001, 0x00040020, 0x00000013, 0x000014e5,
   0x00000008, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
   0x000200f8, 0x00000005, 0x00050041, 0x0000000f, 0x00000010, 0x0000000c,
   0x0000000e, 0x0004003d, 0x00000006, 0x00000011, 0x00000010, 0x00060041,
   0x00000013, 0x00000014, 0x00000011, 0x0000000e, 0x0000000e, 0x0005003e,
   0x00000014, 0x00000012, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
};

/* void main() {} */
static const uint32_t raygen_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x00000006, 0x00000000, 0x00020011,
   0x0000117f, 0x0006000a, 0x5f565053, 0x5f52484b, 0x5f796172, 0x63617274,
   0x00676e69, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0005000f, 0x000014c1,
   0x00000004, 0x6e69616d, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
   0x00000003, 0x00000002, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
   0x00000003, 0x000200f8, 0x00000005, 0x000100fd, 0x00010038,
};

#define SIZE       64
#define STAGE(s)   VK_PIPELINE_STAGE_2_##s##_BIT
#define PUSH_STAGE (VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT)

static bool ray_tracing;
static VkBuffer buffer, staging;
static VkDeviceAddress address;
static VkDeviceMemory memory[2];
static VkPipelineLayout layout;
static VkPipeline render_pipeline, compute_pipeline, ray_pipeline;
static VkCommandPool pool;
static bool failed;

/* What writes the arguments. */
enum producer {
   RENDER,
   COMPUTE,
   COPY,
   /* An earlier submission: the barrier is the first command. */
   EARLIER,
};

enum form { MEMORY, BUFFER, LEGACY, EVENT };

/* What reads them: any but DIRECT. */
enum consumer { INDIRECT, INDIRECT2, PREDICATED, TRACE, TRACE2, DIRECT };

struct test {
   const char *name;
   enum producer producer;
   VkPipelineStageFlags2 stage;
   enum form form;
   enum consumer consumer;
   bool waits;
   /* An independent dispatch comes between the producer and the barrier. */
   bool open;
};

static const struct test tests[] = {
   {"render, graphics, indirect", RENDER, STAGE(ALL_GRAPHICS), MEMORY, INDIRECT,
    true},
   {"render, graphics (buffer barrier), indirect", RENDER, STAGE(ALL_GRAPHICS),
    BUFFER, INDIRECT, true},
   {"render, graphics (vkCmdPipelineBarrier), indirect", RENDER,
    STAGE(ALL_GRAPHICS), LEGACY, INDIRECT, true},
   {"render, graphics (event), indirect", RENDER, STAGE(ALL_GRAPHICS), EVENT,
    INDIRECT, true},
   {"render, graphics, indirect by address", RENDER, STAGE(ALL_GRAPHICS),
    MEMORY, INDIRECT2, true},
   {"render, graphics, predicated", RENDER, STAGE(ALL_GRAPHICS), MEMORY,
    PREDICATED, true},
   {"render, graphics, indirect trace", RENDER, STAGE(ALL_GRAPHICS), MEMORY,
    TRACE, true},
   {"render, graphics, indirect trace 2", RENDER, STAGE(ALL_GRAPHICS), MEMORY,
    TRACE2, true},
   {"render, dispatch; graphics, indirect", RENDER, STAGE(ALL_GRAPHICS), MEMORY,
    INDIRECT, true, true},
   {"render, dispatch; graphics, predicated", RENDER, STAGE(ALL_GRAPHICS),
    MEMORY, PREDICATED, true, true},
   {"dispatch, graphics, indirect", COMPUTE, STAGE(ALL_GRAPHICS), MEMORY,
    INDIRECT, true},
   {"dispatch, graphics, predicated", COMPUTE, STAGE(ALL_GRAPHICS), MEMORY,
    PREDICATED, true},
   {"copy, graphics, indirect", COPY, STAGE(ALL_GRAPHICS), MEMORY, INDIRECT,
    true},
   {"copy, graphics, predicated", COPY, STAGE(ALL_GRAPHICS), MEMORY, PREDICATED,
    true},
   {"earlier render, graphics, indirect", EARLIER, STAGE(ALL_GRAPHICS), MEMORY,
    INDIRECT, true},
   {"earlier render, graphics, predicated", EARLIER, STAGE(ALL_GRAPHICS),
    MEMORY, PREDICATED, true},

   /* The stages by their own names. */
   {"render, indirect stage, indirect", RENDER, STAGE(DRAW_INDIRECT), MEMORY,
    INDIRECT, true},
   {"render, all commands, indirect", RENDER, STAGE(ALL_COMMANDS), MEMORY,
    INDIRECT, true},

   /* Direct dispatches, which the driver lets overlap, and graphics stages that
    * hold no compute work. */
   {"render, graphics, direct", RENDER, STAGE(ALL_GRAPHICS), MEMORY, DIRECT,
    false},
   {"render, dispatch; graphics, direct", RENDER, STAGE(ALL_GRAPHICS), MEMORY,
    DIRECT, false, true},
   {"earlier render, graphics, direct", EARLIER, STAGE(ALL_GRAPHICS), MEMORY,
    DIRECT, false},
   {"render, fragment, indirect", RENDER, STAGE(FRAGMENT_SHADER), MEMORY,
    INDIRECT, false},
   {"render, vertex and fragment, predicated", RENDER,
    STAGE(VERTEX_SHADER) | STAGE(FRAGMENT_SHADER), MEMORY, PREDICATED, false},
};

static void
dispatch(VkCommandBuffer cb)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
   PROC(CmdDispatch)(cb, 1, 1, 1);
}

static void
render(VkCommandBuffer cb)
{
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
   };
   PROC(CmdBeginRendering)(cb, &info);
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, render_pipeline);
   PROC(CmdDraw)(cb, 3, 1, 0, 0);
   PROC(CmdEndRendering)(cb);
}

static void
barrier(VkCommandBuffer cb, const struct test *t)
{
   static const VkPipelineStageFlags2 src_stage[] = {
      [RENDER] = STAGE(FRAGMENT_SHADER),
      [COMPUTE] = STAGE(COMPUTE_SHADER),
      [COPY] = STAGE(COPY),
      [EARLIER] = STAGE(FRAGMENT_SHADER),
   };
   const VkAccessFlags2 src_access = t->producer == COPY
                                        ? VK_ACCESS_2_TRANSFER_WRITE_BIT
                                        : VK_ACCESS_2_SHADER_WRITE_BIT;
   /* Both are defined for vkCmdPipelineBarrier too. */
   const VkAccessFlags2 dst_access =
      t->consumer == PREDICATED ? VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT
                                : VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;

   if (t->form == LEGACY) {
      const VkMemoryBarrier legacy = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = src_access,
         .dstAccessMask = dst_access,
      };
      PROC(CmdPipelineBarrier)
      (cb, src_stage[t->producer], t->stage, 0, 1, &legacy, 0, NULL, 0, NULL);
      return;
   }

   const VkMemoryBarrier2 mem = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage[t->producer],
      .srcAccessMask = src_access,
      .dstStageMask = t->stage,
      .dstAccessMask = dst_access,
   };
   const VkBufferMemoryBarrier2 buf = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = src_stage[t->producer],
      .srcAccessMask = src_access,
      .dstStageMask = t->stage,
      .dstAccessMask = dst_access,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .size = VK_WHOLE_SIZE,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = t->form == BUFFER ? 0 : 1,
      .pMemoryBarriers = &mem,
      .bufferMemoryBarrierCount = t->form == BUFFER ? 1 : 0,
      .pBufferMemoryBarriers = &buf,
   };
   if (t->form == EVENT) {
      const VkEventCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
         .flags = VK_EVENT_CREATE_DEVICE_ONLY_BIT,
      };
      VkEvent event;
      CHECK(PROC(CreateEvent)(device, &info, NULL, &event) == VK_SUCCESS);
      PROC(CmdSetEvent2)(cb, event, &dep);
      PROC(CmdWaitEvents2)(cb, 1, &event, &dep);
      /* Nothing is submitted. */
      PROC(DestroyEvent)(device, event, NULL);
   } else {
      PROC(CmdPipelineBarrier2)(cb, &dep);
   }
}

static void
consume(VkCommandBuffer cb, enum consumer consumer)
{
   const VkStridedDeviceAddressRegionKHR raygen = {
      .deviceAddress = address + 1024,
      .stride = 64,
      .size = 64,
   };
   const VkStridedDeviceAddressRegionKHR none = {0};

   switch (consumer) {
   case INDIRECT:
      PROC(CmdBindPipeline)
      (cb, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
      PROC(CmdDispatchIndirect)(cb, buffer, 0);
      break;
   case INDIRECT2: {
      const VkDispatchIndirect2InfoKHR info = {
         .sType = VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
         .addressRange = {address, sizeof(VkDispatchIndirectCommand)},
      };
      PROC(CmdBindPipeline)
      (cb, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
      PROC(CmdDispatchIndirect2KHR)(cb, &info);
      break;
   }
   case PREDICATED: {
      const VkConditionalRenderingBeginInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
         .buffer = buffer,
      };
      PROC(CmdBeginConditionalRenderingEXT)(cb, &info);
      dispatch(cb);
      PROC(CmdEndConditionalRenderingEXT)(cb);
      break;
   }
   case TRACE:
      PROC(CmdBindPipeline)
      (cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, ray_pipeline);
      PROC(CmdTraceRaysIndirectKHR)(cb, &raygen, &none, &none, &none, address);
      break;
   case TRACE2:
      PROC(CmdBindPipeline)
      (cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, ray_pipeline);
      PROC(CmdTraceRaysIndirect2KHR)(cb, address);
      break;
   case DIRECT:
      dispatch(cb);
      break;
   }
}

static struct hk_cs *
last_stream(struct hk_cmd_buffer *cmd, enum hk_cs_type type)
{
   struct hk_cs *last = NULL;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == type)
         last = cs;
   }
   return last;
}

/* Whether cs starts after what the producer recorded in from, which had this
 * many flushes then and did or did not end in one (or in an intact weak CDM
 * ordering barrier). */
static bool
waits(const struct hk_cs *cs, enum producer producer, const struct hk_cs *from,
      uint32_t flushes, bool flushed, const uint32_t *weak_tail,
      uint32_t weak_word)
{
   if (producer == EARLIER)
      return (cs->sync.dep[HK_SYNC_VDM].prior & HK_SYNC_GFX) != 0;
   /* One stream runs its launches in order across a flush. M1 and M2 already
    * record one after each copy, and none for a barrier right behind it.
    * Single-die HAL200/M5 chips keep pure-buffer global-store transfers
    * coherent with same-stream Mode-1 indirect group-count fetches and
    * conditional-rendering predicate loads under the weak 0x60000160 CDM
    * ordering record (hk_agx3_indirect_xfer_can_stay_weak()). Verify that
    * the barrier armed deferred global-store + indirect visibility and left
    * the producer's trailing ordering barrier intact (not elided). */
   if (cs == from) {
      if (flushed || cs->stats.flushes > flushes)
         return true;
      return producer == COPY &&
             agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) &&
             agx_chip_cdm_indirect_arg_weak(dev->dev.chip) &&
             !agx_chip_indirect_geometry_flush(dev->dev.chip) &&
             cs->has_unflushed_xfer_buffer_only &&
             cs->pending_xfer_visibility_flush &&
             cs->pending_xfer_requires_global_store &&
             cs->pending_indirect_arg_flush &&
             weak_tail && *weak_tail == weak_word &&
             (weak_word >> 29) == AGX_CDM_BLOCK_TYPE_BARRIER;
   }
   const struct hk_cs *cut =
      cs->sync.dep[producer == RENDER ? HK_SYNC_VDM : HK_SYNC_CDM].cut;
   return cut && cut->sync.seq >= from->sync.seq;
}

static void
check(const struct test *t)
{
   if ((t->consumer == TRACE || t->consumer == TRACE2) && !ray_tracing) {
      printf("skip %s\n", t->name);
      return;
   }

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
   PROC(CmdPushConstants)(cb, layout, PUSH_STAGE, 0, sizeof(address), &address);

   const struct hk_cs *from = NULL;
   uint32_t flushes = 0;
   bool flushed = false;
   const uint32_t *weak_tail = NULL;
   uint32_t weak_word = 0;
   switch (t->producer) {
   case RENDER:
      render(cb);
      from = last_stream(cmd, HK_CS_VDM);
      break;
   case COMPUTE:
      dispatch(cb);
      from = last_stream(cmd, HK_CS_CDM);
      break;
   case COPY: {
      const VkBufferCopy region = {.size = 64};
      PROC(CmdCopyBuffer)(cb, staging, buffer, 1, &region);
      hk_copy_pending_drain(cmd);
      from = last_stream(cmd, HK_CS_CDM);
      break;
   }
   case EARLIER:
      break;
   }
   if (t->producer != EARLIER) {
      CHECK(from && from->stats.cmds);
      flushes = from->stats.flushes;
      flushed = from->type == HK_CS_CDM && from->strong_flush_end &&
                from->strong_flush_end == from->current;
      if (from->type == HK_CS_CDM && from->weak_barrier_end &&
          from->weak_barrier_end == from->current &&
          (const uint8_t *)from->current >=
             (const uint8_t *)from->start + AGX3_CDM_BARRIER_SIZE) {
         weak_tail =
            (const uint32_t *)((const uint8_t *)from->current -
                               AGX3_CDM_BARRIER_SIZE);
         weak_word = *weak_tail;
         CHECK((weak_word >> 29) == AGX_CDM_BLOCK_TYPE_BARRIER);
      }
   }
   if (t->open)
      dispatch(cb);
   barrier(cb, t);

   /* The streams the consumer records to: one that was open, and new ones. */
   struct hk_cs *cs = last_stream(cmd, HK_CS_CDM);
   const uint32_t cmds = cs ? cs->stats.cmds : 0;
   consume(cb, t->consumer);
   if (cmd->current_cs.cs)
      hk_flush_pending_indirect(cmd, cmd->current_cs.cs);
   if (!cs) {
      cs = list_first_entry(&cmd->control_streams, struct hk_cs, node);
   } else if (cs->stats.cmds == cmds) {
      cs = list_entry(cs->node.next, struct hk_cs, node);
   }
   unsigned streams = 0, waiting = 0;
   list_for_each_entry_from(struct hk_cs, it, &cs->node, &cmd->control_streams,
                            node) {
      if (it->type != HK_CS_CDM || !it->stats.cmds)
         continue;
      streams++;
      waiting += waits(it, t->producer, from, flushes, flushed, weak_tail,
                       weak_word);
   }
   const bool ok = streams && waiting == (t->waits ? streams : 0);
   printf("%s %-52s %u of %u streams wait, expected %s\n", ok ? "ok  " : "FAIL",
          t->name, waiting, streams, t->waits ? "all" : "none");
   failed |= !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

/* Verify that a BDA-writing vkCmdDispatchIndirect followed by vkCmdSetEvent2
 * preserves cs->may_write_ro_shadow_buf across hk_flush_pending_indirect()
 * (including G15's pre-batch hk_cdm_visibility_flush(dev, cs, true)), both
 * recording+patching HK_ALIAS_SITE_RO_SHADOW when ro_shadow_writable_live == 0
 * and directly emitting FLUSH_MEMORY when ro_shadow_writable_live == 1. */
static void
check_pending_indirect_ro_shadow_set_event(void)
{
   if (!hk_va_tagged_caches(dev->dev.chip) ||
       agx_cdm_ordering_memory_scope(&dev->dev))
      return;

   const bool saved_dynamic = dev->host_alias.dynamic;
   const uint32_t saved_flush_word = dev->host_alias.flush_word;
   const bool saved_may_alias = dev->may_alias_memory;
   if (!dev->host_alias.dynamic) {
      const struct agx3_cdm_barrier_info info = {
         .chip = dev->dev.chip,
         .flags = 0x5,
         .wide_visibility = agx_chip_cdm_memory_scope_wide_vis(dev->dev.chip),
         .flush_memory = agx_chip_has_record(
            dev->dev.chip, AGX_RECORD_CDM_BARRIER_FLUSH_MEMORY),
      };
      uint8_t packed[AGX3_CDM_BARRIER_SIZE];
      CHECK(agx3_cdm_barrier_pack(&info, packed));
      dev->host_alias.flush_word = agx3_cmdstream_load_le32(packed);
      dev->host_alias.dynamic = true;
      dev->may_alias_memory = false;
   }
   CHECK(!hk_cdm_alias_scope(dev));

   const VkMemoryBarrier2 mem = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mem,
   };
   const VkEventCreateInfo ev_info = {
      .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
      .flags = VK_EVENT_CREATE_DEVICE_ONLY_BIT,
   };
   VkEvent event;
   CHECK(PROC(CreateEvent)(device, &ev_info, NULL, &event) == VK_SUCCESS);

   for (unsigned live = 0; live < 2; ++live) {
      p_atomic_set(&dev->ro_shadow_writable_live, live);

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
      PROC(CmdPushConstants)(cb, layout, PUSH_STAGE, 0, sizeof(address),
                             &address);
      PROC(CmdBindPipeline)
      (cb, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
      PROC(CmdDispatchIndirect)(cb, buffer, 0);

      struct hk_cs *cs = cmd->current_cs.cs;
      CHECK(cs != NULL);
      const bool batched = hk_agx3_can_batch_indirect_compute(dev->dev.chip) &&
                           !agx_dev_native_indirect_groups(&dev->dev);
      if (batched)
         CHECK(cs->pending_indirect.size > 0);
      const uint8_t *before_event_cur = cs->current;

      PROC(CmdSetEvent2)(cb, event, &dep);
      CHECK(!cs->pending_indirect.size);

      if (live == 0) {
         unsigned ro_sites = 0;
         uint32_t *ro_word = NULL;
         util_dynarray_foreach(&cmd->alias_sites, struct hk_alias_site, s) {
            if (s->flags & HK_ALIAS_SITE_RO_SHADOW) {
               ro_sites++;
               ro_word = s->word;
            }
         }
         struct vk_command_buffer *vk_cmds[] = {&cmd->vk};
         hk_submit_patch_ro_shadow_sites(dev, vk_cmds, 1);
         const bool ok = cmd->has_ro_shadow_sites && ro_sites > 0 && ro_word &&
                         *ro_word == dev->host_alias.flush_word;
         printf("%s pending_indirect -> SetEvent2 RO-shadow patch site "
                "(ro_sites=%u word=0x%08x want=0x%08x)\n",
                ok ? "ok  " : "FAIL", ro_sites, ro_word ? *ro_word : 0u,
                dev->host_alias.flush_word);
         failed |= !ok;
      } else {
         /* hk_event_write() may append an event-write launch after the flush;
          * verify cs->memory_flush_end landed after the indirect launch itself
          * (strictly past before_event_cur when batched, so G15's pre-batch
          * flush cannot mask a missing post-launch flush). */
         const uint8_t *flush_end = cs->memory_flush_end;
         const uint32_t flush_word =
            flush_end ? *((const uint32_t *)flush_end - 1) : 0u;
         const bool after_launch =
            flush_end && (batched ? flush_end > before_event_cur
                                  : flush_end >= before_event_cur);
         const bool ok = after_launch &&
                         flush_word == dev->host_alias.flush_word;
         printf("%s pending_indirect -> SetEvent2 RO-shadow live flush "
                "(word=0x%08x want=0x%08x)\n",
                ok ? "ok  " : "FAIL", flush_word, dev->host_alias.flush_word);
         failed |= !ok;
      }

      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   p_atomic_set(&dev->ro_shadow_writable_live, 0);
   dev->host_alias.dynamic = saved_dynamic;
   dev->host_alias.flush_word = saved_flush_word;
   dev->may_alias_memory = saved_may_alias;
   PROC(DestroyEvent)(device, event, NULL);
}

static VkBuffer
create_buffer(VkBufferUsageFlags usage, VkDeviceMemory *mem)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536,
      .usage = usage,
   };
   VkBuffer b;
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &b) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, b, &req);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, mem) == VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(device, b, *mem, 0) == VK_SUCCESS);
   return b;
}

static VkPipelineShaderStageCreateInfo
shader_stage(VkShaderStageFlagBits stage, const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &info, NULL, &module) == VK_SUCCESS);
   return (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = stage,
      .module = module,
      .pName = "main",
   };
}

static void
create_render_pipeline(void)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      shader_stage(VK_SHADER_STAGE_VERTEX_BIT, vertex_code,
                   sizeof(vertex_code)),
      shader_stage(VK_SHADER_STAGE_FRAGMENT_BIT, fragment_code,
                   sizeof(fragment_code)),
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
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .layout = layout,
   };
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &render_pipeline) == VK_SUCCESS);
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      PROC(DestroyShaderModule)(device, stages[i].module, NULL);
}

static void
create_compute_pipeline(void)
{
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = shader_stage(VK_SHADER_STAGE_COMPUTE_BIT, compute_code,
                            sizeof(compute_code)),
      .layout = layout,
   };
   CHECK(PROC(CreateComputePipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                      &compute_pipeline) == VK_SUCCESS);
   PROC(DestroyShaderModule)(device, info.stage.module, NULL);
}

static void
create_ray_pipeline(void)
{
   const VkPipelineShaderStageCreateInfo stage = shader_stage(
      VK_SHADER_STAGE_RAYGEN_BIT_KHR, raygen_code, sizeof(raygen_code));
   const VkRayTracingShaderGroupCreateInfoKHR group = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
      .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
      .generalShader = 0,
      .closestHitShader = VK_SHADER_UNUSED_KHR,
      .anyHitShader = VK_SHADER_UNUSED_KHR,
      .intersectionShader = VK_SHADER_UNUSED_KHR,
   };
   const VkRayTracingPipelineCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 1,
      .pStages = &stage,
      .groupCount = 1,
      .pGroups = &group,
      .maxPipelineRayRecursionDepth = 1,
      .layout = layout,
   };
   CHECK(PROC(CreateRayTracingPipelinesKHR)(device, VK_NULL_HANDLE,
                                            VK_NULL_HANDLE, 1, &info, NULL,
                                            &ray_pipeline) == VK_SUCCESS);
   PROC(DestroyShaderModule)(device, stage.module, NULL);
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

   /* The traces need a chip and a kernel with ray tracing pipelines. */
   VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR rt_maintenance1 = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
   };
   VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_pipeline = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
      .pNext = &rt_maintenance1,
   };
   VkPhysicalDeviceFeatures2 supported = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &rt_pipeline,
   };
   IPROC(GetPhysicalDeviceFeatures2)(pdev, &supported);
   ray_tracing = rt_pipeline.rayTracingPipeline &&
                 rt_pipeline.rayTracingPipelineTraceRaysIndirect &&
                 rt_maintenance1.rayTracingPipelineTraceRaysIndirect2;
   rt_maintenance1 = (VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR){
      .sType = rt_maintenance1.sType,
      .rayTracingMaintenance1 = VK_TRUE,
      .rayTracingPipelineTraceRaysIndirect2 = VK_TRUE,
   };
   rt_pipeline = (VkPhysicalDeviceRayTracingPipelineFeaturesKHR){
      .sType = rt_pipeline.sType,
      .pNext = &rt_maintenance1,
      .rayTracingPipeline = VK_TRUE,
      .rayTracingPipelineTraceRaysIndirect = VK_TRUE,
   };

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR address_commands = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR,
      .pNext = ray_tracing ? &rt_pipeline : NULL,
      .deviceAddressCommands = VK_TRUE,
   };
   VkPhysicalDeviceConditionalRenderingFeaturesEXT conditional = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
      .pNext = &address_commands,
      .conditionalRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &conditional,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .bufferDeviceAddress = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f12,
      .features.fragmentStoresAndAtomics = VK_TRUE,
   };
   static const char *const extensions[] = {
      VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME,
      VK_KHR_DEVICE_ADDRESS_COMMANDS_EXTENSION_NAME,
      /* For the traces. */
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
      VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = ray_tracing ? ARRAY_SIZE(extensions) : 2,
      .ppEnabledExtensionNames = extensions,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) == VK_SUCCESS);
   staging = create_buffer(VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &memory[0]);
   buffer = create_buffer(
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
         VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
         VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
         (ray_tracing ? VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR : 0),
      &memory[1]);
   const VkBufferDeviceAddressInfo address_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buffer,
   };
   address = PROC(GetBufferDeviceAddress)(device, &address_info);

   const VkPushConstantRange push = {PUSH_STAGE, 0, sizeof(address)};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   create_render_pipeline();
   create_compute_pipeline();
   if (ray_tracing)
      create_ray_pipeline();

   printf("%s\n", agx_chip_name(dev->dev.chip));
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i)
      check(&tests[i]);
   check_pending_indirect_ro_shadow_set_event();

   PROC(DestroyPipeline)(device, render_pipeline, NULL);
   PROC(DestroyPipeline)(device, compute_pipeline, NULL);
   PROC(DestroyPipeline)(device, ray_pipeline, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyBuffer)(device, staging, NULL);
   PROC(DestroyBuffer)(device, buffer, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(memory); ++i)
      PROC(FreeMemory)(device, memory[i], NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
