/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Draws of task shaders that write memory in every way Vulkan has, on M5, which
 * runs the object program of a task workgroup more than once (mesa#3742). Such
 * a shader must run once per workgroup and view, as a kernel ahead of the
 * render, however the draw gets its grid. One that writes no memory needs no
 * kernel. A shader binary must keep the choice.
 *
 * On a GPU the draws also run, and every invocation must have written once. The
 * no-op DRM shim runs nothing, so --shim leaves that out.
 *
 * Usage: hk_m5_task_writes_draw_test [--shim]
 * Exit status 0 = pass, 77 = no task shaders on this device, or not an M5.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_agx3_vdm_decode.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_shader.h"
#include "libagx_shaders.h"
#include "util/blob.h"

#include "hk_m5_task_writes_shaders.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

#define INSTANCE_FUNCTIONS(X)                                                  \
   X(CreateDevice) X(DestroyInstance) X(EnumerateDeviceExtensionProperties)    \
   X(EnumeratePhysicalDevices) X(GetDeviceProcAddr)                            \
   X(GetPhysicalDeviceMemoryProperties) X(GetPhysicalDeviceProperties)
#define DEVICE_FUNCTIONS(X)                                                    \
   X(AllocateCommandBuffers) X(AllocateDescriptorSets) X(AllocateMemory)       \
   X(BeginCommandBuffer) X(BindBufferMemory) X(BindImageMemory)                \
   X(CmdBeginConditionalRenderingEXT) X(CmdBeginQuery) X(CmdBeginRendering)    \
   X(CmdBindDescriptorSets) X(CmdBindPipeline) X(CmdClearColorImage)           \
   X(CmdCopyImageToBuffer) X(CmdDrawMeshTasksEXT)                              \
   X(CmdDrawMeshTasksIndirectCountEXT) X(CmdDrawMeshTasksIndirectEXT)          \
   X(CmdEndConditionalRenderingEXT) X(CmdEndQuery) X(CmdEndRendering)          \
   X(CmdExecuteCommands) X(CmdPipelineBarrier) X(CmdPushConstants)             \
   X(CmdResetQueryPool) X(CreateBuffer) X(CreateCommandPool)                   \
   X(CreateDescriptorPool) X(CreateDescriptorSetLayout)                        \
   X(CreateGraphicsPipelines) X(CreateImage) X(CreateImageView)                \
   X(CreatePipelineLayout) X(CreateQueryPool) X(CreateShaderModule)            \
   X(DestroyBuffer) X(DestroyCommandPool) X(DestroyDescriptorPool)             \
   X(DestroyDescriptorSetLayout) X(DestroyDevice) X(DestroyImage)              \
   X(DestroyImageView) X(DestroyPipeline) X(DestroyPipelineLayout)             \
   X(DestroyQueryPool) X(DestroyShaderModule) X(EndCommandBuffer)              \
   X(FreeCommandBuffers) X(FreeMemory) X(GetBufferDeviceAddress)               \
   X(GetBufferMemoryRequirements) X(GetDeviceQueue)                            \
   X(GetImageMemoryRequirements) X(GetQueryPoolResults) X(MapMemory)           \
   X(QueueSubmit) X(QueueWaitIdle) X(UpdateDescriptorSets)

static struct {
#define X(name) PFN_vk##name name;
   INSTANCE_FUNCTIONS(X)
   DEVICE_FUNCTIONS(X)
#undef X
} vk;

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties mem_props;

/* What the task stage of the draws recorded, in order: S, s and D resolve a
 * grid on the GPU, for the kernel and for the object program, K runs the
 * kernel, C counts the invocations of an object program. S also takes the
 * kernel's entries from the geometry heap; those of any other kernel were
 * allocated with the recording. */
static char events[32];
static unsigned event_count;

static void
note_event(char event)
{
   CHECK(event_count + 1 < sizeof(events));
   events[event_count++] = event;
   events[event_count] = 0;
}

void __real_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void __real_hk_dispatch_m5_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                  struct hk_shader *s, struct agx_grid grid,
                                  struct agx_workgroup local_size);
void __wrap_hk_dispatch_m5_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                  struct hk_shader *s, struct agx_grid grid,
                                  struct agx_workgroup local_size);

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   if (idx == LIBAGX_TASK_SETUP)
      note_event(((const struct libagx_task_setup_args *)data)->heap ? 'S'
                                                                     : 's');
   else if (idx == LIBAGX_M5_TASK_DISPATCH)
      note_event('D');
   else if (idx == LIBAGX_M5_COUNT_TASK_INVOCATIONS)
      note_event('C');
   __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
}

void
__wrap_hk_dispatch_m5_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             struct hk_shader *s, struct agx_grid grid,
                             struct agx_workgroup local_size)
{
   if (s->info.stage == MESA_SHADER_TASK)
      note_event('K');
   __real_hk_dispatch_m5_native(cmd, cs, s, grid, local_size);
}

/* As in hk_m5_task_writes.task. */
enum form {
   READS,
   SHARED,
   BUFFER_STORE,
   BUFFER_ATOMIC,
   IMAGE_STORE,
   IMAGE_ATOMIC,
   ADDRESS_STORE,
   ADDRESS_ATOMIC,
   FORMS,
};

static const char *const form_name[] = {
   "reads only",   "shared memory only", "buffer store",  "buffer atomic",
   "image store",  "image atomic",       "address store", "address atomic",
};

enum kind {
   DIRECT,
   INDIRECT,
   INDIRECT_COUNT,
   CONDITIONAL,
   DISABLED,
   MULTIVIEW,
   SECONDARY,
   STATISTICS,
   REUSABLE,
   SIMULTANEOUS,
   SIMULTANEOUS_PRIMARY,
   SIMULTANEOUS_SECONDARY,
   KINDS,
};

static const struct {
   const char *name;
   /* What the task stage records, with writes and without. */
   const char *writes, *reads;
   /* How often each task workgroup runs. */
   unsigned runs;
} kinds[KINDS] = {
   [DIRECT] = {"direct", "K", "", 1},
   [INDIRECT] = {"indirect", "SKD", "D", 1},
   /* One of the two draws is past the count. */
   [INDIRECT_COUNT] = {"indirect count", "SKDSKD", "DD", 1},
   [CONDITIONAL] = {"conditional", "sKD", "D", 1},
   [DISABLED] = {"conditional, disabled", "sKD", "D", 0},
   [MULTIVIEW] = {"two views", "KK", "", 2},
   [SECONDARY] = {"secondary command buffer", "K", "", 1},
   [STATISTICS] = {"statistics", "K", "C", 1},
   /* The submissions of a command buffer that may be pending twice at once
    * must not share entries. Those of any other cannot overlap. */
   [REUSABLE] = {"reusable command buffer", "K", "", 1},
   [SIMULTANEOUS] = {"simultaneous use", "SKD", "", 1},
   /* A secondary command buffer is recorded again into its primary, whose use
    * alone counts. */
   [SIMULTANEOUS_PRIMARY] = {"simultaneous use, secondary without", "SKD", "",
                             1},
   [SIMULTANEOUS_SECONDARY] = {"simultaneous use of the secondary only", "K",
                               "", 1},
};

static bool
has_secondary(enum kind kind)
{
   return kind == SECONDARY || kind == SIMULTANEOUS_PRIMARY ||
          kind == SIMULTANEOUS_SECONDARY;
}

static VkCommandBufferUsageFlags
usage(enum kind kind, bool secondary)
{
   if (kind == REUSABLE)
      return 0;
   if (secondary ? kind == SIMULTANEOUS_SECONDARY
                 : kind == SIMULTANEOUS || kind == SIMULTANEOUS_PRIMARY)
      return VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   return VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
}

#define SIZE  64
#define TASKS 4
/* What the tasks read and hand on to the mesh shader. */
#define INPUT      5
#define INPUT_WORD 2000
#define MESH_WORD  1024

/* Byte offsets in the one buffer. */
#define ADDRESS_AT   8192
#define GRIDS_AT     12288
#define COUNT_AT     12352
#define ENABLED_AT   12356
#define DISABLED_AT  12360
#define IMAGE_AT     16384
#define BUFFER_B     32768
#define GRID_STRIDE  16

static VkBuffer buffer;
static uint8_t *map;
static VkDeviceAddress buffer_address;
static VkDescriptorSet set;
static VkPipelineLayout layout;
static VkQueryPool queries;

enum { COLOR, STORAGE, IMAGES };
static struct {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
} images[IMAGES];

static VkDeviceMemory
allocate(VkMemoryRequirements reqs, VkMemoryPropertyFlags flags, bool address)
{
   uint32_t type = 0;
   while (type < mem_props.memoryTypeCount &&
          (!(reqs.memoryTypeBits & (1u << type)) ||
           (mem_props.memoryTypes[type].propertyFlags & flags) != flags))
      type++;
   CHECK(type < mem_props.memoryTypeCount);
   const VkMemoryAllocateFlagsInfo flags_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = address ? &flags_info : NULL,
      .allocationSize = reqs.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   VK(vk.AllocateMemory(dev, &info, NULL, &memory));
   return memory;
}

static void
create_images(void)
{
   for (unsigned i = 0; i < IMAGES; ++i) {
      const VkFormat format =
         i == COLOR ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R32_UINT;
      const uint32_t layers = i == COLOR ? 2 : 1;
      const VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = format,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = layers,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .usage = i == COLOR ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                             : VK_IMAGE_USAGE_STORAGE_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VK(vk.CreateImage(dev, &ici, NULL, &images[i].image));
      VkMemoryRequirements reqs;
      vk.GetImageMemoryRequirements(dev, images[i].image, &reqs);
      images[i].memory = allocate(reqs, 0, false);
      VK(vk.BindImageMemory(dev, images[i].image, images[i].memory, 0));
      const VkImageViewCreateInfo vci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = images[i].image,
         .viewType = i == COLOR ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                : VK_IMAGE_VIEW_TYPE_2D,
         .format = format,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers},
      };
      VK(vk.CreateImageView(dev, &vci, NULL, &images[i].view));
   }
}

static VkPipeline
create_pipeline(uint32_t form, uint32_t threads, uint32_t view_mask)
{
   const struct {
      VkShaderStageFlagBits stage;
      const uint32_t *code;
      size_t size;
   } code[] = {
      {VK_SHADER_STAGE_TASK_BIT_EXT, m5_task_writes_task,
       sizeof(m5_task_writes_task)},
      {VK_SHADER_STAGE_MESH_BIT_EXT, m5_task_writes_mesh,
       sizeof(m5_task_writes_mesh)},
      {VK_SHADER_STAGE_FRAGMENT_BIT, m5_task_writes_frag,
       sizeof(m5_task_writes_frag)},
   };
   const uint32_t constants[] = {form, threads};
   const VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}};
   const VkSpecializationInfo spec = {
      .mapEntryCount = ARRAY_SIZE(entries),
      .pMapEntries = entries,
      .dataSize = sizeof(constants),
      .pData = constants,
   };
   VkShaderModule modules[ARRAY_SIZE(code)];
   VkPipelineShaderStageCreateInfo stages[ARRAY_SIZE(code)];
   for (unsigned i = 0; i < ARRAY_SIZE(code); ++i) {
      const VkShaderModuleCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = code[i].size,
         .pCode = code[i].code,
      };
      VK(vk.CreateShaderModule(dev, &info, NULL, &modules[i]));
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = code[i].stage,
         .module = modules[i],
         .pName = "main",
         .pSpecializationInfo = i == 0 ? &spec : NULL,
      };
   }

   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .viewMask = view_mask,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo viewports = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo multisample = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo blending = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pViewportState = &viewports,
      .pRasterizationState = &rasterization,
      .pMultisampleState = &multisample,
      .pColorBlendState = &blending,
      .layout = layout,
   };
   VkPipeline pipeline;
   VK(vk.CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                 &pipeline));
   for (unsigned i = 0; i < ARRAY_SIZE(code); ++i)
      vk.DestroyShaderModule(dev, modules[i], NULL);
   return pipeline;
}

static void
barrier(VkCommandBuffer cmd)
{
   const VkMemoryBarrier all = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
   };
   vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT |
                            VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &all, 0, NULL, 0, NULL);
}

/* Returns the task shader the draw was recorded with. */
static struct hk_api_shader *
draw(VkCommandBuffer cmd, enum kind kind, VkPipeline pipeline)
{
   const struct {
      uint64_t address;
      uint32_t input_word;
   } push = {buffer_address + ADDRESS_AT, INPUT_WORD};
   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                            &set, 0, NULL);
   vk.CmdPushConstants(cmd, layout, VK_SHADER_STAGE_TASK_BIT_EXT, 0, 12, &push);
   if (kind == INDIRECT)
      vk.CmdDrawMeshTasksIndirectEXT(cmd, buffer, GRIDS_AT, 1, GRID_STRIDE);
   else if (kind == INDIRECT_COUNT)
      vk.CmdDrawMeshTasksIndirectCountEXT(cmd, buffer, GRIDS_AT, buffer,
                                          COUNT_AT, 2, GRID_STRIDE);
   else
      vk.CmdDrawMeshTasksEXT(cmd, TASKS, 1, 1);
   VK_FROM_HANDLE(hk_cmd_buffer, hk_cmd, cmd);
   return hk_cmd->state.gfx.shaders[MESA_SHADER_TASK];
}

static struct hk_api_shader *
record(VkCommandBuffer cmd, VkCommandBuffer secondary, enum kind kind,
       VkPipeline pipeline)
{
   const uint32_t view_mask = kind == MULTIVIEW ? 3 : 0;
   struct hk_api_shader *task = NULL;
   if (has_secondary(kind)) {
      const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
      const VkCommandBufferInheritanceRenderingInfo rendering = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
         .colorAttachmentCount = 1,
         .pColorAttachmentFormats = &format,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      const VkCommandBufferInheritanceInfo inheritance = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
         .pNext = &rendering,
      };
      const VkCommandBufferBeginInfo begin = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = usage(kind, true) |
                  VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
         .pInheritanceInfo = &inheritance,
      };
      VK(vk.BeginCommandBuffer(secondary, &begin));
      task = draw(secondary, kind, pipeline);
      VK(vk.EndCommandBuffer(secondary));
   }

   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = usage(kind, false),
   };
   VK(vk.BeginCommandBuffer(cmd, &begin));
   for (unsigned i = 0; i < IMAGES; ++i) {
      const VkImageMemoryBarrier general = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = images[i].image,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                              VK_REMAINING_ARRAY_LAYERS},
      };
      vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0,
                            NULL, 1, &general);
   }
   const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   const VkClearColorValue zero = {0};
   vk.CmdClearColorImage(cmd, images[STORAGE].image, VK_IMAGE_LAYOUT_GENERAL,
                         &zero, 1, &range);
   vk.CmdResetQueryPool(cmd, queries, 0, 1);
   barrier(cmd);

   if (kind == CONDITIONAL || kind == DISABLED) {
      const VkConditionalRenderingBeginInfoEXT conditional = {
         .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
         .buffer = buffer,
         .offset = kind == CONDITIONAL ? ENABLED_AT : DISABLED_AT,
      };
      vk.CmdBeginConditionalRenderingEXT(cmd, &conditional);
   }
   if (kind == STATISTICS)
      vk.CmdBeginQuery(cmd, queries, 0, 0);
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = images[COLOR].view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = has_secondary(kind)
                  ? VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT : 0,
      .renderArea = {.extent = {SIZE, SIZE}},
      .layerCount = 1,
      .viewMask = view_mask,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
   };
   vk.CmdBeginRendering(cmd, &rendering);
   if (has_secondary(kind))
      vk.CmdExecuteCommands(cmd, 1, &secondary);
   else
      task = draw(cmd, kind, pipeline);
   vk.CmdEndRendering(cmd);
   if (kind == STATISTICS)
      vk.CmdEndQuery(cmd, queries, 0);
   if (kind == CONDITIONAL || kind == DISABLED)
      vk.CmdEndConditionalRenderingEXT(cmd);
   barrier(cmd);
   const VkBufferImageCopy copy = {
      .bufferOffset = IMAGE_AT,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {SIZE, SIZE, 1},
   };
   vk.CmdCopyImageToBuffer(cmd, images[STORAGE].image, VK_IMAGE_LAYOUT_GENERAL,
                           buffer, 1, &copy);
   barrier(cmd);
   return task;
}

static void
reset_buffer(void)
{
   memset(map, 0, BUFFER_B);
   uint32_t *words = (uint32_t *)map;
   words[INPUT_WORD] = INPUT;
   for (unsigned i = 0; i < 2; ++i) {
      const uint32_t grid[3] = {TASKS, 1, 1};
      memcpy(map + GRIDS_AT + i * GRID_STRIDE, grid, sizeof(grid));
   }
   words[COUNT_AT / 4] = 1;
   words[ENABLED_AT / 4] = 1;
}

/* What the GPU wrote. */
static bool
check_result(enum form form, enum kind kind, unsigned threads)
{
   const uint32_t *words = (const uint32_t *)map;
   const uint32_t *written[] = {
      [BUFFER_STORE] = words,
      [BUFFER_ATOMIC] = words,
      [IMAGE_STORE] = words + IMAGE_AT / 4,
      [IMAGE_ATOMIC] = words + IMAGE_AT / 4,
      [ADDRESS_STORE] = words + ADDRESS_AT / 4,
      [ADDRESS_ATOMIC] = words + ADDRESS_AT / 4,
   };
   const unsigned runs = kinds[kind].runs;
   for (unsigned i = 0; form > SHARED && i < TASKS * threads; ++i) {
      if (written[form][i] != runs) {
         printf("  invocation %u wrote %u times, not %u\n", i,
                written[form][i], runs);
         return false;
      }
   }
   for (unsigned i = 0; i < TASKS * 8; ++i) {
      const uint32_t want = i % 8 <= i / 8 ? runs * INPUT : 0;
      if (words[MESH_WORD + i] != want) {
         printf("  child %u of task %u added %u, not %u\n", i % 8, i / 8,
                words[MESH_WORD + i], want);
         return false;
      }
   }
   if (kind == STATISTICS) {
      uint64_t invocations = 0;
      VK(vk.GetQueryPoolResults(
         dev, queries, 0, 1, sizeof(invocations), &invocations,
         sizeof(invocations),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      if (invocations != TASKS * threads) {
         printf("  %llu task invocations counted, not %u\n",
                (unsigned long long)invocations, TASKS * threads);
         return false;
      }
   }
   return true;
}

static VkResult
binary_round_trip(struct hk_device *hk, struct hk_api_shader *task,
                  struct hk_api_shader **copy)
{
   struct blob blob;
   blob_init(&blob);
   CHECK(task->vk.ops->serialize(&hk->vk, &task->vk, &blob) &&
         !blob.out_of_memory);
   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *shader = NULL;
   const VkResult result = hk_device_shader_ops.deserialize(
      &hk->vk, &reader, hk_shader_binary_version(hk->dev.chip), &hk->vk.alloc,
      &shader);
   blob_finish(&blob);
   *copy = result == VK_SUCCESS ? container_of(shader, struct hk_api_shader, vk)
                                : NULL;
   return result;
}

/* A binary, as in a pipeline cache, holds the kernel with its object program.
 * The object program alone would draw what nothing recorded. */
static bool
check_binary(struct hk_api_shader *task, bool writes)
{
   VK_FROM_HANDLE(hk_device, hk, dev);
   struct hk_api_shader *copy;
   VK(binary_round_trip(hk, task, &copy));
   bool ok = copy->variants[HK_TASK_VARIANT_SW].compiled == writes &&
             copy->any_variant_writes_external_memory == writes;
   for (unsigned v = 0; v < HK_TASK_VARIANTS; ++v) {
      const struct hk_shader *a = &task->variants[v], *b = &copy->variants[v];
      ok &= a->compiled == b->compiled && a->code_size == b->code_size &&
            !memcmp(&a->info, &b->info, sizeof(a->info)) &&
            (!a->code_size || !memcmp(a->code_ptr, b->code_ptr, a->code_size));
   }
   hk_api_shader_destroy(&hk->vk, &copy->vk, &hk->vk.alloc);
   if (!ok)
      printf("  the binary holds another shader\n");

   struct hk_shader *sw = &task->variants[HK_TASK_VARIANT_SW];
   if (sw->compiled) {
      const uint32_t code_size = sw->code_size, data_size = sw->data_size;
      sw->compiled = false;
      sw->code_size = sw->data_size = 0;
      const VkResult result = binary_round_trip(hk, task, &copy);
      sw->compiled = true;
      sw->code_size = code_size;
      sw->data_size = data_size;
      if (result != VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT) {
         printf("  a binary without the kernel loads: %d\n", result);
         if (copy)
            hk_api_shader_destroy(&hk->vk, &copy->vk, &hk->vk.alloc);
         ok = false;
      }
   }
   return ok;
}

static bool
has_extensions(VkPhysicalDevice pdev, const char *const *names, unsigned count)
{
   uint32_t n = 0;
   VK(vk.EnumerateDeviceExtensionProperties(pdev, NULL, &n, NULL));
   VkExtensionProperties *props = calloc(n, sizeof(*props));
   CHECK(props);
   VK(vk.EnumerateDeviceExtensionProperties(pdev, NULL, &n, props));
   bool all = true;
   for (unsigned i = 0; i < count; ++i) {
      bool found = false;
      for (uint32_t p = 0; p < n; ++p)
         found |= !strcmp(props[p].extensionName, names[i]);
      if (!found)
         printf("no %s, skipping\n", names[i]);
      all &= found;
   }
   free(props);
   return all;
}

static void
create_layout(VkDescriptorSetLayout *set_layout, VkDescriptorPool *pool)
{
   static const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   VkDescriptorSetLayoutBinding bindings[ARRAY_SIZE(types)];
   VkDescriptorPoolSize sizes[ARRAY_SIZE(types)];
   for (unsigned i = 0; i < ARRAY_SIZE(types); ++i) {
      bindings[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = types[i],
         .descriptorCount = 1,
         .stageFlags =
            VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT,
      };
      sizes[i] = (VkDescriptorPoolSize){types[i], 1};
   }
   const VkDescriptorSetLayoutCreateInfo slci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   VK(vk.CreateDescriptorSetLayout(dev, &slci, NULL, set_layout));
   const VkPushConstantRange push = {VK_SHADER_STAGE_TASK_BIT_EXT, 0, 12};
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   VK(vk.CreatePipelineLayout(dev, &plci, NULL, &layout));
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = ARRAY_SIZE(sizes),
      .pPoolSizes = sizes,
   };
   VK(vk.CreateDescriptorPool(dev, &dpci, NULL, pool));
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = *pool,
      .descriptorSetCount = 1,
      .pSetLayouts = set_layout,
   };
   VK(vk.AllocateDescriptorSets(dev, &dsai, &set));
   const VkDescriptorBufferInfo buffer_info = {buffer, 0, ADDRESS_AT};
   const VkDescriptorImageInfo image_info = {
      .imageView = images[STORAGE].view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   VkWriteDescriptorSet writes[ARRAY_SIZE(types)];
   for (unsigned i = 0; i < ARRAY_SIZE(types); ++i) {
      writes[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .dstBinding = i,
         .descriptorCount = 1,
         .descriptorType = types[i],
         .pBufferInfo = &buffer_info,
         .pImageInfo = &image_info,
      };
   }
   vk.UpdateDescriptorSets(dev, ARRAY_SIZE(writes), writes, 0, NULL);
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");

   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   VK(create_instance(&ici, NULL, &instance));
#define X(name)                                                                \
   vk.name = (PFN_vk##name)vk_icdGetInstanceProcAddr(instance, "vk" #name);    \
   CHECK(vk.name);
   INSTANCE_FUNCTIONS(X)
#undef X
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(vk.EnumeratePhysicalDevices(instance, &count, &pdev) >= VK_SUCCESS &&
         count == 1);
   VkPhysicalDeviceProperties props;
   vk.GetPhysicalDeviceProperties(pdev, &props);
   vk.GetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   printf("%s\n", props.deviceName);

   static const char *const extensions[] = {
      VK_EXT_MESH_SHADER_EXTENSION_NAME,
      VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME,
   };
   if (!has_extensions(pdev, extensions, ARRAY_SIZE(extensions))) {
      vk.DestroyInstance(instance, NULL);
      return 77;
   }

   VkPhysicalDeviceConditionalRenderingFeaturesEXT conditional = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
      .conditionalRendering = VK_TRUE,
   };
   VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .pNext = &conditional,
      .taskShader = VK_TRUE,
      .meshShader = VK_TRUE,
      .multiviewMeshShader = VK_TRUE,
      .meshShaderQueries = VK_TRUE,
   };
   VkPhysicalDeviceVulkan11Features vk11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &mesh,
      .multiview = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &vk11,
      .drawIndirectCount = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &vk12,
      .dynamicRendering = VK_TRUE,
      .maintenance4 = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &vk13,
      .features = {.pipelineStatisticsQuery = VK_TRUE,
                   .vertexPipelineStoresAndAtomics = VK_TRUE},
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
   };
   const VkResult created = vk.CreateDevice(pdev, &dci, NULL, &dev);
   if (created == VK_ERROR_FEATURE_NOT_PRESENT) {
      printf("no task shaders, skipping\n");
      vk.DestroyInstance(instance, NULL);
      return 77;
   }
   VK(created);
#define X(name)                                                                \
   vk.name = (PFN_vk##name)vk.GetDeviceProcAddr(dev, "vk" #name);              \
   CHECK(vk.name);
   DEVICE_FUNCTIONS(X)
#undef X
   VK_FROM_HANDLE(hk_device, hk, dev);
   if (!agx_chip_g17_m5(hk->dev.chip)) {
      printf("not an M5, skipping\n");
      vk.DestroyDevice(dev, NULL);
      vk.DestroyInstance(instance, NULL);
      return 77;
   }
   VkQueue queue;
   vk.GetDeviceQueue(dev, 0, 0, &queue);

   create_images();
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = BUFFER_B,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
               VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VK(vk.CreateBuffer(dev, &bci, NULL, &buffer));
   VkMemoryRequirements reqs;
   vk.GetBufferMemoryRequirements(dev, buffer, &reqs);
   VkDeviceMemory memory = allocate(reqs,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                    true);
   VK(vk.BindBufferMemory(dev, buffer, memory, 0));
   VK(vk.MapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, (void **)&map));
   const VkBufferDeviceAddressInfo address = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buffer,
   };
   buffer_address = vk.GetBufferDeviceAddress(dev, &address);

   VkDescriptorSetLayout set_layout;
   VkDescriptorPool dpool;
   create_layout(&set_layout, &dpool);
   const VkQueryPoolCreateInfo qpci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
      .queryCount = 1,
      .pipelineStatistics =
         VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT,
   };
   VK(vk.CreateQueryPool(dev, &qpci, NULL, &queries));
   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool cpool;
   VK(vk.CreateCommandPool(dev, &cpci, NULL, &cpool));

   /* The workgroup sizes measured in mesa#3742, first the one of every draw. */
   static const uint32_t sizes[] = {16, 1, 3, 31, 32};
   unsigned failed = 0;
   for (unsigned run = 0; run < FORMS * KINDS * ARRAY_SIZE(sizes); ++run) {
      const enum form form = run / (KINDS * ARRAY_SIZE(sizes));
      const enum kind kind = run / ARRAY_SIZE(sizes) % KINDS;
      const uint32_t threads = sizes[run % ARRAY_SIZE(sizes)];
      if (kind != DIRECT && threads != sizes[0])
         continue;

      const bool writes = form > SHARED;
      VkPipeline pipeline =
         create_pipeline(form, threads, kind == MULTIVIEW ? 3 : 0);
      VkCommandBuffer cmds[2];
      for (unsigned i = 0; i < 2; ++i) {
         const VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = cpool,
            .level = i ? VK_COMMAND_BUFFER_LEVEL_SECONDARY
                       : VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
         };
         VK(vk.AllocateCommandBuffers(dev, &cbai, &cmds[i]));
      }
      reset_buffer();
      event_count = 0;
      events[0] = 0;
      struct hk_api_shader *task = record(cmds[0], cmds[1], kind, pipeline);
      VK(vk.EndCommandBuffer(cmds[0]));

      const char *want = writes ? kinds[kind].writes : kinds[kind].reads;
      bool ok = !strcmp(events, want);
      if (!ok)
         printf("  the task stage recorded \"%s\", not \"%s\"\n", events, want);
      if (kind == DIRECT)
         ok &= check_binary(task, writes);
      if (!shim) {
         const VkSubmitInfo submit = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmds[0],
         };
         VK(vk.QueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
         VK(vk.QueueWaitIdle(queue));
         ok &= check_result(form, kind, threads);
      }
      printf("%s %s, %u threads, %s\n", ok ? "ok  " : "FAIL", form_name[form],
             threads, kinds[kind].name);
      failed += !ok;
      vk.FreeCommandBuffers(dev, cpool, 2, cmds);
      vk.DestroyPipeline(dev, pipeline, NULL);
   }

   vk.DestroyCommandPool(dev, cpool, NULL);
   vk.DestroyQueryPool(dev, queries, NULL);
   vk.DestroyDescriptorPool(dev, dpool, NULL);
   vk.DestroyPipelineLayout(dev, layout, NULL);
   vk.DestroyDescriptorSetLayout(dev, set_layout, NULL);
   vk.DestroyBuffer(dev, buffer, NULL);
   vk.FreeMemory(dev, memory, NULL);
   for (unsigned i = 0; i < IMAGES; ++i) {
      vk.DestroyImageView(dev, images[i].view, NULL);
      vk.DestroyImage(dev, images[i].image, NULL);
      vk.FreeMemory(dev, images[i].memory, NULL);
   }
   vk.DestroyDevice(dev, NULL);
   vk.DestroyInstance(instance, NULL);
   printf("%s: test-hk-m5-task-writes-draw\n", failed ? "FAIL" : "PASS");
   return failed ? 1 : 0;
}
