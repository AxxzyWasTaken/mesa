/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Clears an image that was sampled before, or copies to it, at the end of a
 * command buffer, and samples it again in the next one. If the driver writes
 * the compression metadata of the image as plain memory, M5 can go on using the
 * old metadata, and the image doesn't read as what was written.
 *
 * Each round, in one submission:
 *    1. draw into the image: noise before a clear, one value before a copy. So
 *       the metadata has to change: noise doesn't compress, one value does.
 *    2. sample every texel
 *    3. clear the image to one value, or copy noise to it, as the last command
 *       of the command buffer
 *    4. in the next command buffer, sample every texel and count those that
 *       are not what was written
 * Then, in a submission of its own after the GPU has finished, step 4 again.
 * If only the first count is wrong, the memory is right.
 *
 * Runs with D32_SFLOAT, R8G8B8A8_UNORM and B10G11R11_UFLOAT_PACK32, with a
 * render pass that only clears, vkCmdClear*Image, copies from a buffer (whole,
 * a part and in two parts) and from an image, sampling in compute and in
 * fragment shaders. Exit status 0 pass, 1 fail, 2 setup error.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_clear_then_sample_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #call, r_);                               \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define SIZE   256
#define ROUNDS 100
#define PART   101 /* columns of the first part */

/* What the counts are for */
enum { SLOT_BEFORE, SLOT_NEXT, SLOT_IDLE, SLOTS };

/* What writes the image */
enum write {
   CLEAR_PASS,
   CLEAR_COMMAND,
   COPY_BUFFER,
   COPY_PART,
   COPY_PARTS,
   COPY_IMAGE,
   WRITES
};
static const char *const write_names[] = {
   "clear-only pass", "vkCmdClear*Image",  "copy from buffer",
   "copy a part",     "copy in two parts", "copy from image"};

static const struct format {
   const char *name;
   VkFormat format;
   VkImageAspectFlags aspect;
} formats[] = {
   {"D32", VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT},
   {"RGBA8", VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT},
   {"RG11B10", VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_ASPECT_COLOR_BIT},
};
#define FORMATS (sizeof(formats) / sizeof(formats[0]))
#define RUNS    (FORMATS * WRITES * 2)

struct push {
   float value;
   uint32_t slot;
   uint32_t seed;
   uint32_t copies; /* how many columns a copy writes */
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout layout;
static VkPipeline count_comp, count_frag;

static VkDeviceMemory
allocate(VkMemoryRequirements req, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t type = 0;
   while (type < mp.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << type)) ||
           (mp.memoryTypes[type].propertyFlags & flags) != flags))
      type++;
   if (type == mp.memoryTypeCount) {
      fprintf(stderr, "no memory type for %#x\n", flags);
      exit(2);
   }
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(dev, &info, NULL, &memory));
   return memory;
}

static VkPipelineShaderStageCreateInfo
stage(VkShaderStageFlagBits bit, const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(vkCreateShaderModule(dev, &info, NULL, &module));
   return (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = bit,
      .module = module,
      .pName = "main",
   };
}

/* One triangle over a SIZE x SIZE target of this format, or of none */
static VkPipeline
graphics(const uint32_t *frag, size_t frag_size, VkFormat format)
{
   const bool depth = format == VK_FORMAT_D32_SFLOAT;
   const bool colour = format != VK_FORMAT_UNDEFINED && !depth;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = colour,
      .pColorAttachmentFormats = &format,
      .depthAttachmentFormat = depth ? format : VK_FORMAT_UNDEFINED,
   };
   const VkPipelineShaderStageCreateInfo stages[] = {
      stage(VK_SHADER_STAGE_VERTEX_BIT, cts_full, sizeof(cts_full)),
      stage(VK_SHADER_STAGE_FRAGMENT_BIT, frag, frag_size),
   };
   const VkViewport viewport = {0, 0, SIZE, SIZE, 0, 1};
   const VkRect2D scissor = {{0, 0}, {SIZE, SIZE}};
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState =
         &(VkPipelineVertexInputStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState =
         &(VkPipelineInputAssemblyStateCreateInfo){
            .sType =
               VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
      .pViewportState =
         &(VkPipelineViewportStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .pViewports = &viewport,
            .scissorCount = 1,
            .pScissors = &scissor},
      .pRasterizationState =
         &(VkPipelineRasterizationStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .lineWidth = 1},
      .pMultisampleState =
         &(VkPipelineMultisampleStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
      .pDepthStencilState =
         &(VkPipelineDepthStencilStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = depth,
            .depthWriteEnable = depth,
            .depthCompareOp = VK_COMPARE_OP_ALWAYS},
      .pColorBlendState =
         &(VkPipelineColorBlendStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = colour,
            .pAttachments = &blend},
      .layout = layout,
   };
   VkPipeline pipeline;
   CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                   &pipeline));
   return pipeline;
}

static void
barrier(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
        VkImageLayout from, VkImageLayout to)
{
   const VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask =
         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
      .oldLayout = from,
      .newLayout = to,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   vkCmdPipelineBarrier2(
      cmd, &(VkDependencyInfo){.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                               .imageMemoryBarrierCount = 1,
                               .pImageMemoryBarriers = &b});
}

static void
begin(VkCommandBuffer cmd)
{
   CHECK(vkResetCommandBuffer(cmd, 0));
   CHECK(vkBeginCommandBuffer(
      cmd, &(VkCommandBufferBeginInfo){
              .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
}

static void
submit(const VkCommandBuffer *cmds, uint32_t count, VkFence fence)
{
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = count,
      .pCommandBuffers = cmds,
   };
   CHECK(vkQueueSubmit(queue, 1, &info, fence));
   CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 20000000000ull));
   CHECK(vkResetFences(dev, 1, &fence));
}

/* A pass that stores its attachment, if there is one, and clears it to the
 * value, if there is one */
static void
begin_pass(VkCommandBuffer cmd, VkImageView view, bool depth,
           const VkClearValue *value)
{
   VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = depth ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL
                           : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp =
         value ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   if (value)
      att.clearValue = *value;
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = view && !depth,
      .pColorAttachments = &att,
      .pDepthAttachment = view && depth ? &att : NULL,
   };
   vkCmdBeginRendering(cmd, &info);
}

/* Count the texels that are not push->value */
static void
count(VkCommandBuffer cmd, bool frag, VkDescriptorSet set,
      const struct push *push)
{
   const VkPipelineBindPoint point =
      frag ? VK_PIPELINE_BIND_POINT_GRAPHICS : VK_PIPELINE_BIND_POINT_COMPUTE;
   vkCmdBindPipeline(cmd, point, frag ? count_frag : count_comp);
   vkCmdBindDescriptorSets(cmd, point, layout, 0, 1, &set, 0, NULL);
   vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_ALL, 0, sizeof(*push), push);
   if (frag) {
      begin_pass(cmd, VK_NULL_HANDLE, false, NULL);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndRendering(cmd);
   } else {
      vkCmdDispatch(cmd, SIZE / 8, SIZE / 8, 1);
   }
}

static VkBuffer
create_buffer(uint32_t size, VkBufferUsageFlags usage, void **map)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
   };
   VkBuffer buf;
   CHECK(vkCreateBuffer(dev, &info, NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buf, &req);
   VkDeviceMemory memory =
      allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   CHECK(vkBindBufferMemory(dev, buf, memory, 0));
   CHECK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, map));
   return buf;
}

static VkImage
create_image(const struct format *format)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format->format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               (format->aspect == VK_IMAGE_ASPECT_DEPTH_BIT
                   ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                   : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
   };
   VkImage img;
   CHECK(vkCreateImage(dev, &info, NULL, &img));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, img, &req);
   CHECK(vkBindImageMemory(
      dev, img, allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), 0));
   return img;
}

/* The noise that a copy writes: from 16/32 to 31/32, which every format here
 * can hold. The shaders that count have the same hash. */
static void
write_texels(uint32_t *texels, VkFormat format, uint32_t seed)
{
   for (uint32_t y = 0; y < SIZE; ++y) {
      for (uint32_t x = 0; x < SIZE; ++x) {
         uint32_t h =
            (x * 0x9e3779b9u) ^ (y * 0x85ebca6bu) ^ (seed * 0xc2b2ae35u);
         h ^= h >> 15;
         h *= 0x2c1b3c6du;
         h ^= h >> 13;
         const uint32_t m = h & 15;
         const float value = (float)(16 + m) / 32.0f;
         uint32_t *texel = &texels[y * SIZE + x];
         if (format == VK_FORMAT_D32_SFLOAT)
            memcpy(texel, &value, sizeof(value));
         else if (format == VK_FORMAT_R8G8B8A8_UNORM)
            *texel = (uint32_t)(value * 255.0f + 0.5f) * 0x01010101u;
         else
            *texel = (14u << 6 | m << 2) | (14u << 6 | m << 2) << 11 |
                     (14u << 5 | m << 1) << 22;
      }
   }
}

/* A value for a clear, which differs in every round. RG11B10 has six bits of
 * mantissa. */
static float
pick_value(VkFormat format, uint32_t round)
{
   if (format == VK_FORMAT_B10G11R11_UFLOAT_PACK32)
      return (float)(16 + round * 7 % 16) / 32.0f;
   return (float)(20 + round * 37 % 200) / 255.0f;
}

static bool
run(const struct format *format, enum write write, bool frag,
    VkCommandPool pool, VkDescriptorPool desc_pool)
{
   const VkImageAspectFlags aspect = format->aspect;
   const bool depth = aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
   const VkImageLayout ATT = depth ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL
                                   : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   const VkImageLayout READ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   const VkImageLayout DST = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   const VkImageLayout SRC = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   const VkImageLayout WRITTEN = write == CLEAR_PASS ? ATT : DST;

   VkImage img = create_image(format), src = create_image(format);
   const VkImageViewCreateInfo vinfo = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format->format,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   VkImageView view;
   CHECK(vkCreateImageView(dev, &vinfo, NULL, &view));

   volatile uint32_t *bad;
   VkBuffer buf =
      create_buffer(SLOTS * sizeof(uint32_t),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, (void **)&bad);
   uint32_t *texels;
   VkBuffer texel_buf =
      create_buffer(SIZE * SIZE * sizeof(uint32_t),
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, (void **)&texels);
   const VkBufferImageCopy whole = {
      .imageSubresource = {aspect, 0, 0, 1},
      .imageExtent = {SIZE, SIZE, 1},
   };
   /* They meet inside a block of the compression. */
   const uint32_t copies = write < COPY_BUFFER  ? 0
                           : write == COPY_PART ? PART
                                                : SIZE;
   const VkBufferImageCopy parts[] = {
      {.bufferRowLength = SIZE,
       .imageSubresource = {aspect, 0, 0, 1},
       .imageExtent = {PART, SIZE, 1}},
      {.bufferOffset = PART * sizeof(uint32_t),
       .bufferRowLength = SIZE,
       .imageSubresource = {aspect, 0, 0, 1},
       .imageOffset = {PART, 0, 0},
       .imageExtent = {SIZE - PART, SIZE, 1}},
   };

   VkSampler sampler;
   CHECK(vkCreateSampler(
      dev,
      &(VkSamplerCreateInfo){.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO},
      NULL, &sampler));
   VkDescriptorSet set;
   CHECK(vkAllocateDescriptorSets(
      dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = desc_pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &set_layout},
      &set));
   const VkWriteDescriptorSet writes[] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = set,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       .pImageInfo = &(VkDescriptorImageInfo){sampler, view, READ}},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = set,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &(VkDescriptorBufferInfo){buf, 0, VK_WHOLE_SIZE}},
   };
   vkUpdateDescriptorSets(dev, 2, writes, 0, NULL);

   VkPipeline before = graphics(cts_before, sizeof(cts_before), format->format);
   VkCommandBuffer cmds[3];
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 3},
      cmds));
   VkFence fence;
   CHECK(vkCreateFence(
      dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
      NULL, &fence));

   unsigned bad_rounds = 0, most_next = 0, most_idle = 0, fewest_before = ~0u;
   for (uint32_t i = 0; i < ROUNDS; ++i) {
      struct push push = {
         .value = copies ? (float)(i & 1) / 4 : pick_value(format->format, i),
         .slot = SLOT_BEFORE,
         .seed = i,
         .copies = copies,
      };
      VkClearValue value;
      if (depth)
         value.depthStencil = (VkClearDepthStencilValue){push.value, 0};
      else
         value.color = (VkClearColorValue){
            .float32 = {push.value, push.value, push.value, push.value}};
      if (copies)
         write_texels(texels, format->format, i);
      bad[SLOT_BEFORE] = bad[SLOT_NEXT] = bad[SLOT_IDLE] = 0;

      VkCommandBuffer cmd = cmds[0];
      begin(cmd);
      if (write == COPY_IMAGE) {
         barrier(cmd, src, aspect, VK_IMAGE_LAYOUT_UNDEFINED, DST);
         vkCmdCopyBufferToImage(cmd, texel_buf, src, DST, 1, &whole);
         barrier(cmd, src, aspect, DST, SRC);
      }
      barrier(cmd, img, aspect, VK_IMAGE_LAYOUT_UNDEFINED, ATT);
      begin_pass(cmd, view, depth, NULL);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, before);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_ALL, 0, sizeof(push),
                         &push);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndRendering(cmd);
      barrier(cmd, img, aspect, ATT, READ);
      count(cmd, frag, set, &push);
      barrier(cmd, img, aspect, READ, WRITTEN);
      switch (write) {
      case CLEAR_PASS:
         begin_pass(cmd, view, depth, &value);
         vkCmdEndRendering(cmd);
         break;
      case CLEAR_COMMAND:
         if (depth)
            vkCmdClearDepthStencilImage(cmd, img, DST, &value.depthStencil, 1,
                                        &vinfo.subresourceRange);
         else
            vkCmdClearColorImage(cmd, img, DST, &value.color, 1,
                                 &vinfo.subresourceRange);
         break;
      case COPY_BUFFER:
         vkCmdCopyBufferToImage(cmd, texel_buf, img, DST, 1, &whole);
         break;
      case COPY_PART:
      case COPY_PARTS:
         vkCmdCopyBufferToImage(cmd, texel_buf, img, DST,
                                write == COPY_PART ? 1 : 2, parts);
         break;
      case COPY_IMAGE:
         vkCmdCopyImage(cmd, src, SRC, img, DST, 1,
                        &(VkImageCopy){.srcSubresource = {aspect, 0, 0, 1},
                                       .dstSubresource = {aspect, 0, 0, 1},
                                       .extent = {SIZE, SIZE, 1}});
         break;
      case WRITES:
         break;
      }
      CHECK(vkEndCommandBuffer(cmd));

      cmd = cmds[1];
      begin(cmd);
      barrier(cmd, img, aspect, WRITTEN, READ);
      push.slot = SLOT_NEXT;
      count(cmd, frag, set, &push);
      CHECK(vkEndCommandBuffer(cmd));
      submit(cmds, 2, fence);

      cmd = cmds[2];
      begin(cmd);
      push.slot = SLOT_IDLE;
      count(cmd, frag, set, &push);
      CHECK(vkEndCommandBuffer(cmd));
      submit(&cmds[2], 1, fence);

      const unsigned first = bad[SLOT_BEFORE], next = bad[SLOT_NEXT],
                     idle = bad[SLOT_IDLE];
      fewest_before = first < fewest_before ? first : fewest_before;
      most_next = next > most_next ? next : most_next;
      most_idle = idle > most_idle ? idle : most_idle;
      bad_rounds += next || idle;
   }

   /* Nearly every texel written changes. If it doesn't, the test didn't sample
    * what it drew. */
   const bool drew = fewest_before > (copies ? copies : SIZE) * SIZE * 9 / 10;
   printf("%s  %-7s  %-17s  %-8s  bad rounds %3u/%u, most wrong texels %5u, "
          "again when idle %5u%s\n",
          bad_rounds || !drew ? "FAIL" : "pass", format->name,
          write_names[write], frag ? "fragment" : "compute", bad_rounds, ROUNDS,
          most_next, most_idle, drew ? "" : " (drew nothing)");
   return !bad_rounds && drew;
}

int
main(void)
{
   const VkInstanceCreateInfo iinfo = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo =
         &(VkApplicationInfo){.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                              .apiVersion = VK_API_VERSION_1_3},
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&iinfo, NULL, &instance));
   uint32_t n = 1;
   const VkResult res = vkEnumeratePhysicalDevices(instance, &n, &pdev);
   if ((res != VK_SUCCESS && res != VK_INCOMPLETE) || !n) {
      fprintf(stderr, "no Vulkan device\n");
      return 2;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   printf("%s\n", props.deviceName);

   const float priority = 1;
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo dinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos =
         &(VkDeviceQueueCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueCount = 1,
            .pQueuePriorities = &priority},
      .pEnabledFeatures =
         &(VkPhysicalDeviceFeatures){.fragmentStoresAndAtomics = VK_TRUE},
   };
   CHECK(vkCreateDevice(pdev, &dinfo, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_ALL,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings},
      NULL, &set_layout));
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_ALL, 0,
                                                       sizeof(struct push)}},
      NULL, &layout));
   const VkComputePipelineCreateInfo cinfo = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = stage(VK_SHADER_STAGE_COMPUTE_BIT, cts_count_comp,
                     sizeof(cts_count_comp)),
      .layout = layout,
   };
   CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cinfo, NULL,
                                  &count_comp));
   count_frag =
      graphics(cts_count_frag, sizeof(cts_count_frag), VK_FORMAT_UNDEFINED);

   VkCommandPool pool;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT},
      NULL, &pool));
   const VkDescriptorPoolSize sizes[] = {
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, RUNS},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, RUNS},
   };
   VkDescriptorPool desc_pool;
   CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = RUNS,
         .poolSizeCount = 2,
         .pPoolSizes = sizes},
      NULL, &desc_pool));

   bool ok = true;
   for (enum write w = 0; w < WRITES; ++w) {
      for (unsigned f = 0; f < FORMATS; ++f) {
         ok &= run(&formats[f], w, false, pool, desc_pool);
         ok &= run(&formats[f], w, true, pool, desc_pool);
      }
   }
   return ok ? 0 : 1;
}
