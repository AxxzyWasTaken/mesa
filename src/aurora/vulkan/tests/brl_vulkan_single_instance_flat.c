/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A fragment shader that selects constants with a flat varying made from the
 * instance index (D3D11's SV_InstanceID in a pixel shader). In a draw of one
 * instance the varying is zero, and Borealis links a fragment program that
 * uses the zero instead (hk_nir_single_instance.h). That program is wrong for
 * a draw of more instances, and only the instance count, which is no state,
 * tells the two apart.
 *
 * The test records one pass that changes nothing but the draws: one instance,
 * three, one again, a base instance, and the same indexed and indirect. It
 * does so before and after the inline-blend programs were compiled in the
 * background, without and with blending, and compares each image with a CPU
 * reference.
 *
 * Usage: brl-vulkan-single-instance-flat [--shim]
 * --shim: nothing is executed, do not check images.
 * Exit status 0 = pass, 77 = skip.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "brl_vulkan_single_instance_flat_shaders.h"
#include "vulkan_compile_count.h"

#define CHECK(call)                                                            \
  do {                                                                         \
    VkResult r = (call);                                                       \
    if (r != VK_SUCCESS) {                                                     \
      fprintf(stderr, "%s: %d\n", #call, r);                                   \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

#define SIZE 64
#define CELL 16
#define CELLS 16
#define INSTANCES 3

enum kind { DIRECT, INDEXED, INDIRECT, INDEXED_INDIRECT };

/* Every cell is drawn once. A draw of n instances fills n cells. */
static const struct draw {
  enum kind kind;
  uint32_t cell, instances, first_instance;
} draws[] = {
    {DIRECT, 0, 1, 0},   {DIRECT, 1, 3, 0},          {DIRECT, 4, 1, 0},
    {DIRECT, 5, 1, 2},   {INDEXED, 6, 1, 0},         {INDEXED, 7, 3, 0},
    {INDEXED, 10, 1, 1}, {INDIRECT, 11, 1, 0},       {DIRECT, 12, 1, 0},
    {INDIRECT, 13, 2, 0}, {INDEXED_INDIRECT, 15, 1, 0},
};
#define DRAWS (sizeof(draws) / sizeof(draws[0]))

static const float colours[2 * INSTANCES][4] = {
    {1.0f, 0.0f, 0.0f, 1.0f},   {0.0f, 0.0f, 1.0f, 0.5f},
    {0.0f, 1.0f, 0.0f, 0.75f},  {1.0f, 1.0f, 0.0f, 0.25f},
    {0.25f, 0.5f, 1.0f, 0.5f},  {0.75f, 0.0f, 0.5f, 1.0f},
};
static const float clear[4] = {0.25f, 0.5f, 0.75f, 1.0f};
static const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;

/* One host-visible buffer holds all of the test's data. */
enum {
  CONSTANTS = 0,
  INDICES = 256,
  INDIRECT_ARGS = 512,
  READBACK = 4096,
  BUFFER_SIZE = READBACK + SIZE * SIZE * 4,
};

static VkPhysicalDevice pdev;
static VkDevice dev;

static uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties m;
  vkGetPhysicalDeviceMemoryProperties(pdev, &m);
  for (uint32_t i = 0; i < m.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (m.memoryTypes[i].propertyFlags & want) == want)
      return i;
  fprintf(stderr, "no memory type\n");
  exit(2);
}

static VkShaderModule module(const uint32_t *code, size_t size) {
  VkShaderModule m;
  CHECK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size,
      .pCode = code}, NULL, &m));
  return m;
}

static VkPipeline pipeline(VkPipelineLayout layout, VkShaderModule vs,
                           VkShaderModule fs, bool blend) {
  VkPipeline p;
  CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
          .colorAttachmentCount = 1, .pColorAttachmentFormats = &format},
      .stageCount = 2,
      .pStages = (VkPipelineShaderStageCreateInfo[]){
          {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
           VK_SHADER_STAGE_VERTEX_BIT, vs, "main", NULL},
          {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
           VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", NULL}},
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
          .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
          .viewportCount = 1,
          .pViewports = &(VkViewport){0, 0, SIZE, SIZE, 0, 1},
          .scissorCount = 1, .pScissors = &(VkRect2D){{0, 0}, {SIZE, SIZE}}},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
          .lineWidth = 1},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
          .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
          .attachmentCount = 1,
          .pAttachments = &(VkPipelineColorBlendAttachmentState){
              .blendEnable = blend,
              .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
              .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
              .colorBlendOp = VK_BLEND_OP_ADD,
              .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
              .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
              .alphaBlendOp = VK_BLEND_OP_ADD, .colorWriteMask = 0xf}},
      .layout = layout}, NULL, &p));
  return p;
}

/* The largest difference from the reference in a channel. */
static unsigned compare(const uint8_t *pixels, bool blend) {
  unsigned worst = 0;
  for (unsigned d = 0; d < DRAWS; d++) {
    for (unsigned i = 0; i < draws[d].instances; i++) {
      const unsigned cell = draws[d].cell + i;
      unsigned diff = 0;
      for (unsigned n = 0; n < CELL * CELL; n++) {
        const unsigned px = n % CELL, py = n / CELL;
        const unsigned x = cell % 4 * CELL + px, y = cell / 4 * CELL + py;
        const float u = (px + 0.5f) / CELL;
        float src[4];
        for (unsigned c = 0; c < 4; c++)
          src[c] = colours[2 * i][c] * (1 - u) + colours[2 * i + 1][c] * u;
        for (unsigned c = 0; c < 4; c++) {
          const float want = blend && c < 3
              ? src[c] * src[3] + clear[c] * (1 - src[3]) : src[c];
          const int got = pixels[(y * SIZE + x) * 4 + c];
          const unsigned delta = abs(got - (int)lrintf(want * 255.0f));
          diff = delta > diff ? delta : diff;
        }
      }
      if (diff > 1)
        fprintf(stderr, "draw %u (kind %d, %u instances), instance %u: "
                "off by %u\n", d, draws[d].kind, draws[d].instances, i, diff);
      worst = diff > worst ? diff : worst;
    }
  }
  return worst;
}

int main(int argc, char **argv) {
  const bool shim = argc > 1 && !strcmp(argv[1], "--shim");
  setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);
  /* Reports each inline-blend program as compiled or refused. */
  setenv("AURORA_MESA_DEBUG", "perf", 1);
  compile_count_enable();

  VkInstance inst;
  CHECK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
          .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
          .apiVersion = VK_API_VERSION_1_3}}, NULL, &inst));
  uint32_t n = 1;
  vkEnumeratePhysicalDevices(inst, &n, &pdev);
  if (n == 0) {
    fprintf(stderr, "no Vulkan device\n");
    return 2;
  }
  VkPhysicalDeviceVulkan11Features have11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceFeatures2 have = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &have11};
  vkGetPhysicalDeviceFeatures2(pdev, &have);
  if (!have11.shaderDrawParameters || !have.features.drawIndirectFirstInstance) {
    printf("SKIP: no draw parameters\n");
    return 77;
  }
  CHECK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceVulkan13Features){
          .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
          .dynamicRendering = VK_TRUE,
          .pNext = &(VkPhysicalDeviceVulkan11Features){
              .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
              .shaderDrawParameters = VK_TRUE}},
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
          .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1,
          .pQueuePriorities = (float[]){1}},
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){
          .drawIndirectFirstInstance = VK_TRUE}}, NULL, &dev));
  VkQueue queue;
  vkGetDeviceQueue(dev, 0, 0, &queue);

  VkImage img;
  CHECK(vkCreateImage(dev, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
      .format = format, .extent = {SIZE, SIZE, 1}, .mipLevels = 1,
      .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT}, NULL, &img));
  VkMemoryRequirements mr;
  vkGetImageMemoryRequirements(dev, img, &mr);
  VkDeviceMemory img_mem, buf_mem;
  CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
      .memoryTypeIndex = memory_type(mr.memoryTypeBits, 0)}, NULL, &img_mem));
  CHECK(vkBindImageMemory(dev, img, img_mem, 0));
  VkImageView view;
  CHECK(vkCreateImageView(dev, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, NULL, &view));

  VkBuffer buf;
  CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = BUFFER_SIZE,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
               VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT}, NULL, &buf));
  vkGetBufferMemoryRequirements(dev, buf, &mr);
  CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
      .memoryTypeIndex = memory_type(mr.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)},
      NULL, &buf_mem));
  CHECK(vkBindBufferMemory(dev, buf, buf_mem, 0));
  uint8_t *map;
  CHECK(vkMapMemory(dev, buf_mem, 0, BUFFER_SIZE, 0, (void **)&map));
  memset(map, 0, BUFFER_SIZE);
  memcpy(map + CONSTANTS, colours, sizeof(colours));
  memcpy(map + INDICES, (uint16_t[]){0, 1, 2, 3}, 4 * sizeof(uint16_t));
  for (unsigned d = 0; d < DRAWS; d++) {
    uint8_t *args = map + INDIRECT_ARGS + d * 32;
    const uint32_t vertex = draws[d].cell * 4;
    if (draws[d].kind == INDEXED_INDIRECT)
      *(VkDrawIndexedIndirectCommand *)args = (VkDrawIndexedIndirectCommand){
          4, draws[d].instances, 0, vertex, draws[d].first_instance};
    else
      *(VkDrawIndirectCommand *)args = (VkDrawIndirectCommand){
          4, draws[d].instances, vertex, draws[d].first_instance};
  }

  VkDescriptorSetLayout set_layout;
  CHECK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &(VkDescriptorSetLayoutBinding){
          0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
          NULL}}, NULL, &set_layout));
  VkDescriptorPool set_pool;
  CHECK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &(VkDescriptorPoolSize){
          VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}}, NULL, &set_pool));
  VkDescriptorSet set;
  CHECK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = set_pool, .descriptorSetCount = 1,
      .pSetLayouts = &set_layout}, &set));
  vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = &(VkDescriptorBufferInfo){buf, CONSTANTS, 128}}, 0, NULL);
  VkPipelineLayout layout;
  CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &set_layout}, NULL, &layout));
  const VkShaderModule vs =
      module(single_instance_flat_vert, sizeof(single_instance_flat_vert));
  const VkShaderModule fs =
      module(single_instance_flat_frag, sizeof(single_instance_flat_frag));
  VkCommandPool pool;
  CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));

  bool ok = true;
  for (unsigned blend = 0; blend < 2; blend++) {
    struct compile_count count;
    compile_count_begin(&count);
    const VkPipeline p = pipeline(layout, vs, fs, blend);

    for (unsigned pass = 0; pass < 2; pass++) {
      VkCommandBuffer cmd;
      CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
          .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
          .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
          .commandBufferCount = 1}, &cmd));
      CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
          .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0,
                           NULL, 0, NULL, 1, &(VkImageMemoryBarrier){
          .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
          .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
          .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
          .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          .image = img,
          .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}});
      vkCmdBeginRendering(cmd, &(VkRenderingInfo){
          .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
          .renderArea = {{0, 0}, {SIZE, SIZE}}, .layerCount = 1,
          .colorAttachmentCount = 1,
          .pColorAttachments = &(VkRenderingAttachmentInfo){
              .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
              .imageView = view,
              .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
              .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
              .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
              .clearValue.color.float32 = {clear[0], clear[1], clear[2],
                                           clear[3]}}});
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                              1, &set, 0, NULL);
      vkCmdBindIndexBuffer(cmd, buf, INDICES, VK_INDEX_TYPE_UINT16);
      for (unsigned d = 0; d < DRAWS; d++) {
        const struct draw *draw = &draws[d];
        const VkDeviceSize args = INDIRECT_ARGS + d * 32;
        switch (draw->kind) {
        case DIRECT:
          vkCmdDraw(cmd, 4, draw->instances, draw->cell * 4,
                    draw->first_instance);
          break;
        case INDEXED:
          vkCmdDrawIndexed(cmd, 4, draw->instances, 0, draw->cell * 4,
                           draw->first_instance);
          break;
        case INDIRECT:
          vkCmdDrawIndirect(cmd, buf, args, 1, 0);
          break;
        case INDEXED_INDIRECT:
          vkCmdDrawIndexedIndirect(cmd, buf, args, 1, 0);
          break;
        }
      }
      vkCmdEndRendering(cmd);
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL,
                           1, &(VkImageMemoryBarrier){
          .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
          .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          .image = img,
          .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}});
      vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             buf, 1, &(VkBufferImageCopy){
          .bufferOffset = READBACK,
          .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
          .imageExtent = {SIZE, SIZE, 1}});
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &(VkMemoryBarrier){
          .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_HOST_READ_BIT}, 0, NULL, 0, NULL);
      CHECK(vkEndCommandBuffer(cmd));
      CHECK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
          .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
          .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
      vkFreeCommandBuffers(dev, pool, 1, &cmd);

      if (!shim) {
        const unsigned worst = compare(map + READBACK, blend);
        printf("blend %u, pass %u: off by at most %u\n", blend, pass, worst);
        ok &= worst <= 1;
      }

      /* The second pass draws with whatever the first one had compiled. */
      if (!pass)
        for (unsigned i = 0; i < 200 && compile_count_inline_blend(&count) < 2;
             i++)
          usleep(5000);
    }
    vkDestroyPipeline(dev, p, NULL);
    printf("blend %u: inline-blend programs compiled %u, refused %u\n", blend,
           compile_count_inline_blend(&count),
           compile_count_inline_blend_refused(&count));
  }

  vkDestroyCommandPool(dev, pool, NULL);
  vkDestroyShaderModule(dev, vs, NULL);
  vkDestroyShaderModule(dev, fs, NULL);
  vkDestroyPipelineLayout(dev, layout, NULL);
  vkDestroyDescriptorPool(dev, set_pool, NULL);
  vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
  vkDestroyBuffer(dev, buf, NULL);
  vkFreeMemory(dev, buf_mem, NULL);
  vkDestroyImageView(dev, view, NULL);
  vkDestroyImage(dev, img, NULL);
  vkFreeMemory(dev, img_mem, NULL);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(inst, NULL);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
