/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A geometry shader draw that rasterizes nothing (run under the no-op DRM
 * shim, one run per chip).
 *
 * The stages before rasterization of such a draw run as kernels, in a stream
 * ahead of the render. The stream does not wait for image barriers as long as
 * no draw in it reads images or writes memory. A later draw that does has to
 * add the wait, also if its geometry shader emits no vertex and there is
 * nothing to record in the render: its kernels run all the same.
 *
 * Record a pass that writes an image, a barrier for the vertex shader, and a
 * pass with two draws. The first one opens the stream and needs no wait. The
 * vertex shader of the second one reads the image and stores what it reads.
 * Check that the stream then waits for the render that writes the image. As a
 * control, record the same with a second draw that rasterizes a triangle.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"

#include "hk_empty_draw_waits_empty_geom.spv.h"
#include "hk_empty_draw_waits_frag.spv.h"
#include "hk_empty_draw_waits_geom.spv.h"
#include "hk_empty_draw_waits_reads_vert.spv.h"
#include "hk_empty_draw_waits_vert.spv.h"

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

#define SIZE         64
#define COLOR_FORMAT VK_FORMAT_R8G8B8A8_UNORM
#define DEPTH_FORMAT VK_FORMAT_D32_SFLOAT

/* The attachment of the pass with the two draws. The stream of a pass with only
 * depth starts with fewer waits. */
enum target { COLOR, DEPTH, TARGETS };
static const char *const targets[TARGETS] = {
   [COLOR] = "colour pass",
   [DEPTH] = "depth-only pass",
};

enum draw { WRITES_IMAGE, OPENS_STREAM, READS_IMAGE, READS_IMAGE_EMPTY, DRAWS };

struct image {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static VkPipelineLayout layout;
static VkDescriptorSet set;
static VkPipeline pipelines[TARGETS][DRAWS];
static struct image source, attachments[TARGETS];

static VkDeviceMemory
allocate(const VkMemoryRequirements *req)
{
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &info, NULL, &memory) == VK_SUCCESS);
   return memory;
}

static struct image
create_image(enum target target, VkImageUsageFlags usage)
{
   const VkFormat format = target == DEPTH ? DEPTH_FORMAT : COLOR_FORMAT;
   struct image i;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage | (target == DEPTH
                           ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                           : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &i.image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, i.image, &req);
   i.memory = allocate(&req);
   CHECK(PROC(BindImageMemory)(device, i.image, i.memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = i.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {target == DEPTH ? VK_IMAGE_ASPECT_DEPTH_BIT
                                           : VK_IMAGE_ASPECT_COLOR_BIT,
                           0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &i.view) == VK_SUCCESS);
   return i;
}

static void
destroy_image(const struct image *i)
{
   PROC(DestroyImageView)(device, i->view, NULL);
   PROC(DestroyImage)(device, i->image, NULL);
   PROC(FreeMemory)(device, i->memory, NULL);
}

static void
begin_pass(VkCommandBuffer cb, enum target target, const struct image *image)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = image->view,
      .imageLayout = target == DEPTH ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL
                                     : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = target == COLOR,
      .pColorAttachments = target == COLOR ? &att : NULL,
      .pDepthAttachment = target == DEPTH ? &att : NULL,
   };
   PROC(CmdBeginRendering)(cb, &info);
}

static void
draw(VkCommandBuffer cb, enum target target, enum draw which)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                         pipelines[target][which]);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);
   /* The driver can run a small pass of up to HK_FS2CS_MAX_TRIS triangles as a
    * dispatch. Nine instances keep it a render. */
   PROC(CmdDraw)(cb, 3, 9, 0, 0);
}

static void
source_barrier(VkCommandBuffer cb)
{
   const VkImageMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = source.image,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   PROC(CmdPipelineBarrier2)(cb, &(VkDependencyInfo){
                                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                    .imageMemoryBarrierCount = 1,
                                    .pImageMemoryBarriers = &barrier,
                                 });
}

static void
check(VkCommandPool pool, enum target target, enum draw second)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

   begin_pass(cb, COLOR, &source);
   draw(cb, COLOR, WRITES_IMAGE);
   const struct hk_cs *writer = cmd->current_cs.gfx;
   CHECK(writer && writer->stats.cmds);
   PROC(CmdEndRendering)(cb);
   source_barrier(cb);

   begin_pass(cb, target, &attachments[target]);
   draw(cb, target, OPENS_STREAM);
   const struct hk_cs *render = cmd->current_cs.gfx;
   const struct hk_cs *kernels = cmd->current_cs.pre_gfx;
   CHECK(render && render != writer && render->stats.cmds && kernels);
   const uint32_t draws = render->stats.cmds;

   draw(cb, target, second);
   /* The second draw is what it should be, and in the same stream. */
   CHECK(cmd->current_cs.gfx == render && cmd->current_cs.pre_gfx == kernels);
   CHECK(render->stats.cmds == draws + (second != READS_IMAGE_EMPTY));
   const struct hk_sync_dep *dep = &kernels->sync.dep[HK_SYNC_VDM];
   const bool waits = dep->cut && dep->cut->sync.seq >= writer->sync.seq;
   printf("%s %-16s %-20s %s\n",
          agx_chip_name(hk_cmd_buffer_device(cmd)->dev.chip), targets[target],
          second == READS_IMAGE_EMPTY ? "rasterizes nothing" : "rasterizes",
          waits ? "waits" : "doesn't wait   WRONG");
   failures += !waits;

   PROC(CmdEndRendering)(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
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

/* Without a geometry shader if gs is null. */
static VkPipeline
create_pipeline(enum target target, VkShaderModule vs, VkShaderModule gs,
                VkShaderModule fs)
{
   VkPipelineShaderStageCreateInfo stages[3];
   unsigned stage_count = 0;
   const struct {
      VkShaderStageFlagBits stage;
      VkShaderModule module;
   } modules[] = {
      {VK_SHADER_STAGE_VERTEX_BIT, vs},
      {VK_SHADER_STAGE_GEOMETRY_BIT, gs},
      {VK_SHADER_STAGE_FRAGMENT_BIT, fs},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(modules); ++i) {
      if (modules[i].module == VK_NULL_HANDLE)
         continue;
      stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = modules[i].stage,
         .module = modules[i].module,
         .pName = "main",
      };
   }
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
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = target == DEPTH,
      .depthWriteEnable = target == DEPTH,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = target == COLOR,
      .pAttachments = &blend,
   };
   const VkFormat format = COLOR_FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = target == COLOR,
      .pColorAttachmentFormats = &format,
      .depthAttachmentFormat =
         target == DEPTH ? DEPTH_FORMAT : VK_FORMAT_UNDEFINED,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = stage_count,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .layout = layout,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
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
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .pEnabledFeatures =
         &(VkPhysicalDeviceFeatures){
            .geometryShader = VK_TRUE,
            .vertexPipelineStoresAndAtomics = VK_TRUE,
         },
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);

   source = create_image(COLOR, VK_IMAGE_USAGE_SAMPLED_BIT);
   for (unsigned t = 0; t < TARGETS; ++t)
      attachments[t] = create_image(t, 0);

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 256,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VkBuffer buffer;
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   const VkDeviceMemory buffer_memory = allocate(&req);
   CHECK(PROC(BindBufferMemory)(device, buffer, buffer_memory, 0) ==
         VK_SUCCESS);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   VkDescriptorSetLayout set_layout;
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_layout_info, NULL,
                                         &set_layout) == VK_SUCCESS);
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkDescriptorPoolSize pool_sizes[] = {
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   const VkDescriptorPoolCreateInfo set_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = ARRAY_SIZE(pool_sizes),
      .pPoolSizes = pool_sizes,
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
   const VkDescriptorImageInfo image = {
      .imageView = source.view,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkDescriptorBufferInfo range = {buffer, 0, VK_WHOLE_SIZE};
   const VkWriteDescriptorSet writes[] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &image,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &range,
      },
   };
   PROC(UpdateDescriptorSets)(device, ARRAY_SIZE(writes), writes, 0, NULL);

   const VkShaderModule vs = MODULE(vert_spv);
   const VkShaderModule vs_reads = MODULE(reads_vert_spv);
   const VkShaderModule gs = MODULE(geom_spv);
   const VkShaderModule gs_empty = MODULE(empty_geom_spv);
   const VkShaderModule fs = MODULE(frag_spv);
   pipelines[COLOR][WRITES_IMAGE] =
      create_pipeline(COLOR, vs, VK_NULL_HANDLE, fs);
   for (unsigned t = 0; t < TARGETS; ++t) {
      pipelines[t][OPENS_STREAM] = create_pipeline(t, vs, gs, fs);
      pipelines[t][READS_IMAGE] = create_pipeline(t, vs_reads, gs, fs);
      pipelines[t][READS_IMAGE_EMPTY] =
         create_pipeline(t, vs_reads, gs_empty, fs);
   }

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);
   for (unsigned t = 0; t < TARGETS; ++t) {
      context = targets[t];
      check(pool, t, READS_IMAGE);
      check(pool, t, READS_IMAGE_EMPTY);
   }

   context = "teardown";
   PROC(DestroyCommandPool)(device, pool, NULL);
   for (unsigned t = 0; t < TARGETS; ++t) {
      for (unsigned i = 0; i < DRAWS; ++i)
         PROC(DestroyPipeline)(device, pipelines[t][i], NULL);
      destroy_image(&attachments[t]);
   }
   destroy_image(&source);
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyShaderModule)(device, vs_reads, NULL);
   PROC(DestroyShaderModule)(device, gs, NULL);
   PROC(DestroyShaderModule)(device, gs_empty, NULL);
   PROC(DestroyShaderModule)(device, fs, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
