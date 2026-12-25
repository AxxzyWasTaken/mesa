/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A recorded dispatch must still trace rays after the driver has replaced its
 * program. A shader whose sampled descriptors can change after recording is
 * compiled without the emulation of custom border colours. The first sampler
 * that needs it makes the driver patch the emulating twin into dispatches
 * recorded before, at submission, or already in vkEndCommandBuffer when the
 * command buffer allows simultaneous use. The twin's program has to load the
 * uniforms of the ray query like the recorded one.
 *
 * Every case traces a triangle that covers the left half of the grid, and
 * samples a texture past its edge. The late sampler has a custom border, so the
 * border colour shows that the twin ran, and the distances show that its rays
 * did. A dispatch in front of it fills the uniforms with zeros: what a program
 * does not load is undefined, and would otherwise often be the right block,
 * left by an earlier ray query.
 *
 * Each case has a device of its own, because the emulation stays on once a
 * sampler needed it. The shader cache is off, because it remembers that too.
 *
 * Usage: hk-vulkan-ray-query-twins [--shim]
 * The no-op DRM shim runs nothing, so --shim does not check the results.
 * Exit status 0 = pass, 1 = fail, 77 = the device lacks a feature.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_ray_query_twins_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #call, r_);                               \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define WIDTH      64u
#define PIXELS     (WIDTH * WIDTH)
#define GROUPS     (WIDTH / 8u)
#define TEXEL      0.25f
#define BORDER     0.75f
#define TIMEOUT_NS UINT64_C(20000000000)

enum patch {
   PATCH_NONE,
   PATCH_AT_SUBMIT,
   PATCH_AT_END,
};

static const char *const patch_names[] = {
   [PATCH_NONE] = "as recorded",
   [PATCH_AT_SUBMIT] = "patched at submit",
   [PATCH_AT_END] = "simultaneous use",
};

struct buffer {
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkDeviceAddress address;
   void *map;
};

static VkPhysicalDevice pdev;
static VkDevice dev;

static bool
has_extension(const char *name)
{
   uint32_t count = 0;
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, NULL));
   VkExtensionProperties *props = calloc(count, sizeof(*props));
   if (!props)
      exit(2);
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, props));
   bool found = false;
   for (uint32_t i = 0; i < count; ++i)
      found |= !strcmp(props[i].extensionName, name);
   free(props);
   return found;
}

static VkDeviceMemory
allocate(const VkMemoryRequirements *reqs, VkMemoryPropertyFlags flags,
         bool address)
{
   VkPhysicalDeviceMemoryProperties mem;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mem);
   uint32_t type = 0;
   while (type < mem.memoryTypeCount &&
          (!(reqs->memoryTypeBits & (1u << type)) ||
           (mem.memoryTypes[type].propertyFlags & flags) != flags))
      type++;
   if (type == mem.memoryTypeCount) {
      fprintf(stderr, "no memory type with flags 0x%x\n", flags);
      exit(2);
   }
   const VkMemoryAllocateFlagsInfo address_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = address ? &address_info : NULL,
      .allocationSize = reqs->size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(dev, &mai, NULL, &memory));
   return memory;
}

/* A mapped, zeroed buffer. */
static struct buffer
create_buffer(VkDeviceSize size, VkBufferUsageFlags usage)
{
   struct buffer b;
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   CHECK(vkCreateBuffer(dev, &bci, NULL, &b.buffer));
   VkMemoryRequirements reqs;
   vkGetBufferMemoryRequirements(dev, b.buffer, &reqs);
   b.memory = allocate(&reqs,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       true);
   CHECK(vkBindBufferMemory(dev, b.buffer, b.memory, 0));
   CHECK(vkMapMemory(dev, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map));
   memset(b.map, 0, size);
   const VkBufferDeviceAddressInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = b.buffer,
   };
   b.address = vkGetBufferDeviceAddress(dev, &info);
   return b;
}

static void
destroy_buffer(struct buffer *b)
{
   vkDestroyBuffer(dev, b->buffer, NULL);
   vkFreeMemory(dev, b->memory, NULL);
}

struct accel {
   VkAccelerationStructureKHR handle;
   VkDeviceAddress address;
   struct buffer storage;
   struct buffer scratch;
};

#define GET(name) PFN_##name name##_ = (PFN_##name)vkGetDeviceProcAddr(dev, #name)

/* Record the build of a structure with one primitive. */
static struct accel
build_accel(VkCommandBuffer cmd, VkAccelerationStructureTypeKHR type,
            const VkAccelerationStructureGeometryKHR *geometry)
{
   GET(vkGetAccelerationStructureBuildSizesKHR);
   GET(vkCreateAccelerationStructureKHR);
   GET(vkGetAccelerationStructureDeviceAddressKHR);
   GET(vkCmdBuildAccelerationStructuresKHR);

   struct accel as;
   VkAccelerationStructureBuildGeometryInfoKHR build = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = type,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1,
      .pGeometries = geometry,
   };
   const uint32_t primitives = 1;
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   vkGetAccelerationStructureBuildSizesKHR_(
      dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &primitives,
      &sizes);
   as.storage = create_buffer(
      sizes.accelerationStructureSize,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   /* No device may need more than 256 bytes of scratch alignment. */
   as.scratch = create_buffer(sizes.buildScratchSize + 256,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   const VkAccelerationStructureCreateInfoKHR aci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = as.storage.buffer,
      .size = sizes.accelerationStructureSize,
      .type = type,
   };
   CHECK(vkCreateAccelerationStructureKHR_(dev, &aci, NULL, &as.handle));
   const VkAccelerationStructureDeviceAddressInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = as.handle,
   };
   as.address = vkGetAccelerationStructureDeviceAddressKHR_(dev, &info);

   build.dstAccelerationStructure = as.handle;
   build.scratchData.deviceAddress =
      (as.scratch.address + 255) & ~(VkDeviceAddress)255;
   const VkAccelerationStructureBuildRangeInfoKHR range = {
      .primitiveCount = primitives,
   };
   const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range;
   vkCmdBuildAccelerationStructuresKHR_(cmd, 1, &build, &ranges);

   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
   };
   vkCmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0, 1, &barrier, 0, NULL, 0, NULL);
   return as;
}

static void
destroy_accel(struct accel *as)
{
   GET(vkDestroyAccelerationStructureKHR);
   vkDestroyAccelerationStructureKHR_(dev, as->handle, NULL);
   destroy_buffer(&as->storage);
   destroy_buffer(&as->scratch);
}

static void
image_barrier(VkCommandBuffer cmd, VkImage image, VkAccessFlags src,
              VkAccessFlags dst, VkImageLayout from, VkImageLayout to,
              VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage)
{
   const VkImageMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = src,
      .dstAccessMask = dst,
      .oldLayout = from,
      .newLayout = to,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, NULL, 0, NULL, 1,
                        &barrier);
}

static VkSampler
create_sampler(bool border)
{
   const VkSamplerCustomBorderColorCreateInfoEXT custom = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .customBorderColor.float32 = {BORDER, BORDER, BORDER, BORDER},
      .format = VK_FORMAT_R32_SFLOAT,
   };
   const VkSamplerAddressMode mode = border
                                        ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
                                        : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
   const VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = border ? &custom : NULL,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = mode,
      .addressModeV = mode,
      .addressModeW = mode,
      .borderColor = border ? VK_BORDER_COLOR_FLOAT_CUSTOM_EXT
                            : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
   };
   VkSampler sampler;
   CHECK(vkCreateSampler(dev, &sci, NULL, &sampler));
   return sampler;
}

static void
write_sampler(VkDescriptorSet set, VkSampler sampler, VkImageView view)
{
   const VkDescriptorImageInfo info = {
      sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &info,
   };
   vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);
}

static VkPipeline
create_pipeline(VkPipelineLayout layout, const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(vkCreateShaderModule(dev, &smci, NULL, &module));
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
   VkPipeline pipeline;
   CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                  &pipeline));
   vkDestroyShaderModule(dev, module, NULL);
   return pipeline;
}

/* Submit and wait. Exits if the work hangs: nothing can be destroyed then. */
static VkResult
submit(VkQueue queue, VkCommandBuffer cmd)
{
   const VkFenceCreateInfo fci = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence;
   CHECK(vkCreateFence(dev, &fci, NULL, &fence));
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   VkResult r = vkQueueSubmit(queue, 1, &info, fence);
   if (r == VK_SUCCESS)
      r = vkWaitForFences(dev, 1, &fence, VK_TRUE, TIMEOUT_NS);
   if (r == VK_TIMEOUT) {
      printf("FAIL the submission did not complete\n");
      fflush(stdout);
      _Exit(1);
   }
   vkDestroyFence(dev, fence, NULL);
   return r;
}

/* The distance to the triangle in the plane z = 1 + x / 4 + y / 8, which ends
 * at x = 1/2, for a ray along z from z = -1. */
static float
expected_distance(uint32_t x, uint32_t y)
{
   const float u = (x + 0.5f) / WIDTH, v = (y + 0.5f) / WIDTH;
   return x < WIDTH / 2 ? 2.0f + 0.25f * u + 0.125f * v : -1.0f;
}

static bool
check_results(const float *out, bool border)
{
   uint32_t bad_rays = 0, bad_texels = 0, hits = 0, first = 0;
   for (uint32_t i = 0; i < PIXELS; ++i) {
      const uint32_t x = i % WIDTH, y = i / WIDTH;
      const float distance = expected_distance(x, y);
      const bool outside = (x + 0.5f) * 1.5f > WIDTH ||
                           (y + 0.5f) * 1.5f > WIDTH;
      const float texel = border && outside ? BORDER : TEXEL;
      hits += out[2 * i] > 0.0f;
      /* Negated, so that a NaN counts as wrong. */
      if (!(fabsf(out[2 * i] - distance) < 0.01f) && !bad_rays++)
         first = i;
      bad_texels += !(fabsf(out[2 * i + 1] - texel) < 0.01f);
   }
   if (bad_rays) {
      printf("  %u of %u rays are wrong (%u hits, not %u); ray %u,%u: "
             "distance %f, not %f\n",
             bad_rays, PIXELS, hits, PIXELS / 2, first % WIDTH, first / WIDTH,
             out[2 * first],
             expected_distance(first % WIDTH, first / WIDTH));
   }
   if (bad_texels) {
      printf("  %u of %u texels are wrong%s\n", bad_texels, PIXELS,
             border ? ": the recorded program may not have been replaced" : "");
   }
   return !bad_rays && !bad_texels;
}

/* Returns 0 for a pass, 1 for a failure and 77 if a feature is missing. */
static int
run_case(bool candidates, bool indirect, enum patch patch, bool shim)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-vulkan-ray-query-twins",
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 1;
   VkResult r = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0) {
      fprintf(stderr, "no Vulkan device\n");
      exit(2);
   }

   static bool named;
   if (!named) {
      VkPhysicalDeviceDriverProperties driver = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &driver,
      };
      vkGetPhysicalDeviceProperties2(pdev, &props);
      printf("%s, %s\n", props.properties.deviceName, driver.driverInfo);
      named = true;
   }

   const char *extensions[] = {
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME,
   };
   const uint32_t extension_count = sizeof(extensions) / sizeof(extensions[0]);
   for (uint32_t i = 0; i < extension_count; ++i) {
      if (!has_extension(extensions[i])) {
         printf("no %s, skipping\n", extensions[i]);
         vkDestroyInstance(instance, NULL);
         return 77;
      }
   }

   VkPhysicalDeviceCustomBorderColorFeaturesEXT border_features = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
      .customBorderColors = VK_TRUE,
   };
   VkPhysicalDeviceRayQueryFeaturesKHR ray_query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .pNext = &border_features,
      .rayQuery = VK_TRUE,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR as_features = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &ray_query,
      .accelerationStructure = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &as_features,
      .descriptorIndexing = VK_TRUE,
      .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &vk12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = extension_count,
      .ppEnabledExtensionNames = extensions,
   };
   r = vkCreateDevice(pdev, &dci, NULL, &dev);
   if (r == VK_ERROR_FEATURE_NOT_PRESENT) {
      printf("a feature is missing, skipping\n");
      vkDestroyInstance(instance, NULL);
      return 77;
   }
   CHECK(r);
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = 0,
   };
   VkCommandPool cpool;
   CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cpool));
   const VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cpool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 2,
   };
   VkCommandBuffer cmds[2];
   CHECK(vkAllocateCommandBuffers(dev, &cbai, cmds));
   const VkCommandBuffer setup = cmds[0], cmd = cmds[1];

   /* The texture, all TEXEL, and the acceleration structures. */
   const VkImageCreateInfo imci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32_SFLOAT,
      .extent = {4, 4, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkImage image;
   CHECK(vkCreateImage(dev, &imci, NULL, &image));
   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(dev, image, &reqs);
   VkDeviceMemory image_memory = allocate(&reqs, 0, false);
   CHECK(vkBindImageMemory(dev, image, image_memory, 0));
   const VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R32_SFLOAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView view;
   CHECK(vkCreateImageView(dev, &ivci, NULL, &view));

   const VkBufferUsageFlags input =
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
   static const float vertices[9] = {
      0.5f, -4.0f, 0.625f, 0.5f, 5.0f, 1.75f, -8.5f, 0.5f, -1.0625f,
   };
   struct buffer vertex_buffer = create_buffer(sizeof(vertices), input);
   memcpy(vertex_buffer.map, vertices, sizeof(vertices));
   struct buffer instance_buffer =
      create_buffer(sizeof(VkAccelerationStructureInstanceKHR), input);

   const VkCommandBufferBeginInfo setup_begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(setup, &setup_begin));
   image_barrier(setup, image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT);
   const VkClearColorValue colour = {.float32 = {TEXEL, TEXEL, TEXEL, TEXEL}};
   vkCmdClearColorImage(setup, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        &colour, 1, &ivci.subresourceRange);
   image_barrier(setup, image, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_SHADER_READ_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

   const VkAccelerationStructureGeometryKHR triangles = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles =
         {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = vertex_buffer.address,
            .vertexStride = 3 * sizeof(float),
            .maxVertex = 2,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
         },
   };
   struct accel blas = build_accel(
      setup, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, &triangles);
   const VkAccelerationStructureInstanceKHR instance_data = {
      .transform.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}},
      .mask = 0xff,
      .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
      .accelerationStructureReference = blas.address,
   };
   memcpy(instance_buffer.map, &instance_data, sizeof(instance_data));
   const VkAccelerationStructureGeometryKHR instances = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances =
         {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .data.deviceAddress = instance_buffer.address,
         },
   };
   struct accel tlas = build_accel(
      setup, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, &instances);
   CHECK(vkEndCommandBuffer(setup));
   CHECK(submit(queue, setup));

   /* Only the sampler binding can change after recording. */
   VkDescriptorSetLayoutBinding bindings[4];
   static const VkDescriptorType types[4] = {
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
   };
   VkDescriptorPoolSize pool_sizes[4];
   for (uint32_t i = 0; i < 4; ++i) {
      bindings[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = types[i],
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
      pool_sizes[i] = (VkDescriptorPoolSize){types[i], 1};
   }
   static const VkDescriptorBindingFlags binding_flags[4] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 4,
      .pBindingFlags = binding_flags,
   };
   const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &flags_info,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      .bindingCount = 4,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &set_layout));
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &layout));
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
      .maxSets = 1,
      .poolSizeCount = 4,
      .pPoolSizes = pool_sizes,
   };
   VkDescriptorPool dpool;
   CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkDescriptorSet set;
   CHECK(vkAllocateDescriptorSets(dev, &dsai, &set));

   struct buffer out = create_buffer(2 * PIXELS * 2 * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   struct buffer zeros =
      create_buffer(32 * 4 * sizeof(float), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
   struct buffer grid = create_buffer(sizeof(VkDispatchIndirectCommand),
                                      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
   const VkDispatchIndirectCommand groups = {GROUPS, GROUPS, 1};
   memcpy(grid.map, &groups, sizeof(groups));
   memset(out.map, 0xff, 2 * PIXELS * 2 * sizeof(float));

   const VkWriteDescriptorSetAccelerationStructureKHR as_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   const VkDescriptorBufferInfo out_info = {out.buffer, 0, VK_WHOLE_SIZE};
   const VkDescriptorBufferInfo zeros_info = {zeros.buffer, 0, VK_WHOLE_SIZE};
   const VkWriteDescriptorSet writes[3] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_write,
       .dstSet = set,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = types[1]},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = set,
       .dstBinding = 2,
       .descriptorCount = 1,
       .descriptorType = types[2],
       .pBufferInfo = &out_info},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = set,
       .dstBinding = 3,
       .descriptorCount = 1,
       .descriptorType = types[3],
       .pBufferInfo = &zeros_info},
   };
   vkUpdateDescriptorSets(dev, 3, writes, 0, NULL);
   VkSampler edge_sampler = create_sampler(false);
   VkSampler border_sampler = VK_NULL_HANDLE;
   write_sampler(set, edge_sampler, view);

   VkPipeline fill = create_pipeline(layout, ray_query_twins_fill,
                                     sizeof(ray_query_twins_fill));
   VkPipeline trace =
      candidates ? create_pipeline(layout, ray_query_twins_candidates,
                                   sizeof(ray_query_twins_candidates))
                 : create_pipeline(layout, ray_query_twins_opaque,
                                   sizeof(ray_query_twins_opaque));

   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = patch == PATCH_AT_END
                  ? VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT
                  : 0,
   };
   CHECK(vkBeginCommandBuffer(cmd, &begin));
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                           &set, 0, NULL);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fill);
   vkCmdDispatch(cmd, GROUPS, GROUPS, 1);
   const VkMemoryBarrier between = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &between, 0,
                        NULL, 0, NULL);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, trace);
   if (indirect)
      vkCmdDispatchIndirect(cmd, grid.buffer, 0);
   else
      vkCmdDispatch(cmd, GROUPS, GROUPS, 1);
   const VkMemoryBarrier to_host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host, 0, NULL, 0,
                        NULL);
   CHECK(vkEndCommandBuffer(cmd));

   if (patch != PATCH_NONE) {
      border_sampler = create_sampler(true);
      write_sampler(set, border_sampler, view);
   }
   r = submit(queue, cmd);

   bool ok = r == VK_SUCCESS;
   if (!ok)
      printf("  the submission failed: %d\n", r);
   else if (!shim)
      ok = check_results(out.map, patch != PATCH_NONE);
   printf("%s %s rays, %s dispatch, %s\n", ok ? "ok  " : "FAIL",
          candidates ? "candidate" : "opaque", indirect ? "indirect" : "direct",
          patch_names[patch]);
   fflush(stdout);

   vkDestroyPipeline(dev, trace, NULL);
   vkDestroyPipeline(dev, fill, NULL);
   vkDestroySampler(dev, border_sampler, NULL);
   vkDestroySampler(dev, edge_sampler, NULL);
   destroy_buffer(&grid);
   destroy_buffer(&zeros);
   destroy_buffer(&out);
   vkDestroyDescriptorPool(dev, dpool, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
   destroy_accel(&tlas);
   destroy_accel(&blas);
   destroy_buffer(&instance_buffer);
   destroy_buffer(&vertex_buffer);
   vkDestroyImageView(dev, view, NULL);
   vkDestroyImage(dev, image, NULL);
   vkFreeMemory(dev, image_memory, NULL);
   vkDestroyCommandPool(dev, cpool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   return ok ? 0 : 1;
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");
   setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);

   unsigned failed = 0;
   for (enum patch patch = PATCH_NONE; patch <= PATCH_AT_END; ++patch) {
      for (unsigned i = 0; i < 4; ++i) {
         const int result = run_case(i & 1, i & 2, patch, shim);
         if (result == 77)
            return 77;
         failed += result;
      }
   }
   printf("%s\n", failed ? "FAIL" : "pass");
   return failed ? 1 : 0;
}
