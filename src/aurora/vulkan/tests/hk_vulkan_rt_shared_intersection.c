/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Hit groups that share an intersection shader each have an any-hit shader of
 * their own, or none. Every ray meets a box whose hit group leaves a different
 * result. Controls give each group its own copy of the intersection shader.
 *
 * Traces rays, so this needs a device, not the no-op DRM shim. Exits 77 (skip)
 * if the device has no ray tracing pipelines.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "hk_vulkan_rt_shared_intersection_shaders.h"

#define REQUIRE(x)                                                             \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK_CHECK(x)                                                            \
   do {                                                                        \
      VkResult r_ = (x);                                                       \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #x, r_);                                  \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define ALIGN_UP(x, a) (((x) + (a) - 1) / (a) * (a))

/* The closest-hit shader sets bit 0 of the payload, the miss shader bit 1, and
 * an any-hit shader its mark. The one with mark 0x400 then ignores the hit. */
enum { KINDS = 4 };
static const struct {
   const char *name;
   uint32_t mark, expected;
} kinds[KINDS] = {
   {"any-hit shader A", 0x100, 0x101},
   {"any-hit shader B", 0x200, 0x201},
   {"no any-hit shader", 0, 0x001},
   {"any-hit shader that ignores the hit", 0x400, 0x402},
};

/* An application may put the stages from FIRST_HIT_STAGE on, and the groups
 * from GROUP_HIT on, into a library. */
enum {
   STAGE_RGEN,
   STAGE_MISS,
   FIRST_HIT_STAGE,
   STAGE_CHIT = FIRST_HIT_STAGE,
   STAGE_ISEC,
   STAGE_AHIT = STAGE_ISEC + KINDS,
   STAGE_COUNT = STAGE_AHIT + KINDS,
};
enum { GROUP_RGEN, GROUP_MISS, GROUP_HIT, GROUP_COUNT = GROUP_HIT + KINDS };

#define FUNCTIONS(X)                                                           \
   X(vkCreateAccelerationStructureKHR)                                         \
   X(vkDestroyAccelerationStructureKHR)                                        \
   X(vkGetAccelerationStructureBuildSizesKHR)                                  \
   X(vkGetAccelerationStructureDeviceAddressKHR)                               \
   X(vkCmdBuildAccelerationStructuresKHR)                                      \
   X(vkCreateRayTracingPipelinesKHR)                                           \
   X(vkGetRayTracingShaderGroupHandlesKHR)                                     \
   X(vkCmdTraceRaysKHR)
#define DECLARE(name) static PFN_##name name##_;
FUNCTIONS(DECLARE)

struct buffer {
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkDeviceAddress address;
   void *map;
};

struct scene {
   struct buffer input, storage;
   VkAccelerationStructureKHR handle;
   VkDeviceAddress address;
};

struct push {
   uint64_t scene, results;
};

static VkPhysicalDevice physical;
static VkDevice dev;
static VkQueue queue;
static VkCommandBuffer cmd;
static VkPipelineLayout layout;
static VkShaderModule rgen, miss, chit, isec, ahit;
static VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_props;
static VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props;
static unsigned failures;

static struct buffer
create_buffer(VkDeviceSize size, VkBufferUsageFlags usage)
{
   const VkBufferCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   struct buffer b;
   VK_CHECK(vkCreateBuffer(dev, &ci, NULL, &b.buffer));

   VkMemoryRequirements reqs;
   vkGetBufferMemoryRequirements(dev, b.buffer, &reqs);
   VkPhysicalDeviceMemoryProperties memory;
   vkGetPhysicalDeviceMemoryProperties(physical, &memory);
   const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < memory.memoryTypeCount &&
          (!(reqs.memoryTypeBits & 1u << type) ||
           (memory.memoryTypes[type].propertyFlags & want) != want))
      type++;
   REQUIRE(type < memory.memoryTypeCount);

   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = reqs.size,
      .memoryTypeIndex = type,
   };
   VK_CHECK(vkAllocateMemory(dev, &ai, NULL, &b.memory));
   VK_CHECK(vkBindBufferMemory(dev, b.buffer, b.memory, 0));
   VK_CHECK(vkMapMemory(dev, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map));
   b.address = vkGetBufferDeviceAddress(
      dev, &(VkBufferDeviceAddressInfo){
              .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
              .buffer = b.buffer,
           });
   return b;
}

static void
destroy_buffer(struct buffer *b)
{
   vkDestroyBuffer(dev, b->buffer, NULL);
   vkFreeMemory(dev, b->memory, NULL);
}

static void
begin(void)
{
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_CHECK(vkBeginCommandBuffer(cmd, &info));
}

static void
submit(void)
{
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
      &barrier, 0, NULL, 0, NULL);
   VK_CHECK(vkEndCommandBuffer(cmd));
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   VK_CHECK(vkQueueSubmit(queue, 1, &info, VK_NULL_HANDLE));
   VK_CHECK(vkQueueWaitIdle(queue));
}

/* Takes over `input`. */
static struct scene
build(VkAccelerationStructureTypeKHR type, struct buffer input,
      const VkAccelerationStructureGeometryKHR *geometry, uint32_t count)
{
   struct scene s = {.input = input};
   VkAccelerationStructureBuildGeometryInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = type,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1,
      .pGeometries = geometry,
   };
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   vkGetAccelerationStructureBuildSizesKHR_(
      dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &count,
      &sizes);

   s.storage = create_buffer(
      sizes.accelerationStructureSize,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   const VkAccelerationStructureCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = s.storage.buffer,
      .size = sizes.accelerationStructureSize,
      .type = type,
   };
   VK_CHECK(vkCreateAccelerationStructureKHR_(dev, &ci, NULL, &s.handle));

   const uint32_t align =
      as_props.minAccelerationStructureScratchOffsetAlignment;
   struct buffer scratch = create_buffer(sizes.buildScratchSize + align,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   info.dstAccelerationStructure = s.handle;
   info.scratchData.deviceAddress = ALIGN_UP(scratch.address, align);
   const VkAccelerationStructureBuildRangeInfoKHR range = {
      .primitiveCount = count,
   };
   const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range;
   begin();
   vkCmdBuildAccelerationStructuresKHR_(cmd, 1, &info, &ranges);
   submit();
   destroy_buffer(&scratch);

   s.address = vkGetAccelerationStructureDeviceAddressKHR_(
      dev, &(VkAccelerationStructureDeviceAddressInfoKHR){
              .sType =
                 VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
              .accelerationStructure = s.handle,
           });
   return s;
}

static void
destroy_scene(struct scene *s)
{
   vkDestroyAccelerationStructureKHR_(dev, s->handle, NULL);
   destroy_buffer(&s->storage);
   destroy_buffer(&s->input);
}

static struct scene
build_box(void)
{
   const VkBufferUsageFlags usage =
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
   struct buffer input = create_buffer(sizeof(VkAabbPositionsKHR), usage);
   *(VkAabbPositionsKHR *)input.map = (VkAabbPositionsKHR){-1, -1, -1, 1, 1, 1};
   /* Not opaque: any-hit shaders run. */
   const VkAccelerationStructureGeometryKHR geometry = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .geometry.aabbs = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
         .data.deviceAddress = input.address,
         .stride = sizeof(VkAabbPositionsKHR),
      },
   };
   return build(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, input,
                &geometry, 1);
}

static struct scene
build_instances(VkDeviceAddress box)
{
   const VkBufferUsageFlags usage =
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
   struct buffer input =
      create_buffer(KINDS * sizeof(VkAccelerationStructureInstanceKHR), usage);
   VkAccelerationStructureInstanceKHR *instances = input.map;
   for (unsigned i = 0; i < KINDS; ++i) {
      instances[i] = (VkAccelerationStructureInstanceKHR){
         .transform.matrix = {{1, 0, 0, 4.0f * i}, {0, 1, 0, 0}, {0, 0, 1, 0}},
         .mask = 0xff,
         .instanceShaderBindingTableRecordOffset = i,
         .accelerationStructureReference = box,
      };
   }
   const VkAccelerationStructureGeometryKHR geometry = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = input.address,
      },
   };
   return build(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, input, &geometry,
                KINDS);
}

/* Hit group i is of kind (first + i) % KINDS. */
static VkPipeline
create_pipeline(bool shared, bool library, uint32_t depth, unsigned first)
{
   VkPipelineShaderStageCreateInfo stages[STAGE_COUNT];
   VkRayTracingShaderGroupCreateInfoKHR groups[GROUP_COUNT];
   for (unsigned i = 0; i < STAGE_COUNT; ++i) {
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pName = "main",
      };
   }
#define STAGE(i, bit, m)                                                       \
   stages[i].stage = VK_SHADER_STAGE_##bit##_BIT_KHR, stages[i].module = m
   STAGE(STAGE_RGEN, RAYGEN, rgen);
   STAGE(STAGE_MISS, MISS, miss);
   STAGE(STAGE_CHIT, CLOSEST_HIT, chit);
   static const VkSpecializationMapEntry entry = {.size = sizeof(uint32_t)};
   VkSpecializationInfo marks[KINDS];
   for (unsigned k = 0; k < KINDS; ++k) {
      STAGE(STAGE_ISEC + k, INTERSECTION, isec);
      STAGE(STAGE_AHIT + k, ANY_HIT, ahit);
      marks[k] = (VkSpecializationInfo){
         .mapEntryCount = 1,
         .pMapEntries = &entry,
         .dataSize = sizeof(kinds[k].mark),
         .pData = &kinds[k].mark,
      };
      stages[STAGE_AHIT + k].pSpecializationInfo = &marks[k];
   }
#undef STAGE

   const unsigned base = library ? FIRST_HIT_STAGE : 0;
   for (unsigned g = 0; g < GROUP_COUNT; ++g) {
      groups[g] = (VkRayTracingShaderGroupCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
         .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
         .generalShader = g == GROUP_RGEN ? STAGE_RGEN : STAGE_MISS,
         .closestHitShader = VK_SHADER_UNUSED_KHR,
         .anyHitShader = VK_SHADER_UNUSED_KHR,
         .intersectionShader = VK_SHADER_UNUSED_KHR,
      };
      if (g < GROUP_HIT)
         continue;
      const unsigned i = g - GROUP_HIT, k = (first + i) % KINDS;
      groups[g].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
      groups[g].generalShader = VK_SHADER_UNUSED_KHR;
      groups[g].closestHitShader = STAGE_CHIT - base;
      groups[g].intersectionShader = STAGE_ISEC + (shared ? 0 : i) - base;
      if (kinds[k].mark)
         groups[g].anyHitShader = STAGE_AHIT + k - base;
   }

   const VkRayTracingPipelineInterfaceCreateInfoKHR interface = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR,
      .maxPipelineRayPayloadSize = sizeof(uint32_t),
      .maxPipelineRayHitAttributeSize = 2 * sizeof(float),
   };
   VkRayTracingPipelineCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = STAGE_COUNT,
      .pStages = stages,
      .groupCount = GROUP_COUNT,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = depth,
      .layout = layout,
   };
   VkPipeline hits = VK_NULL_HANDLE, pipeline;
   const VkPipelineLibraryCreateInfoKHR libraries = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = 1,
      .pLibraries = &hits,
   };
   if (library) {
      ci.pLibraryInterface = &interface;
      VkRayTracingPipelineCreateInfoKHR lci = ci;
      lci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
      lci.stageCount -= FIRST_HIT_STAGE;
      lci.pStages += FIRST_HIT_STAGE;
      lci.groupCount -= GROUP_HIT;
      lci.pGroups += GROUP_HIT;
      VK_CHECK(vkCreateRayTracingPipelinesKHR_(dev, VK_NULL_HANDLE,
                                               VK_NULL_HANDLE, 1, &lci, NULL,
                                               &hits));
      ci.stageCount = FIRST_HIT_STAGE;
      ci.groupCount = GROUP_HIT;
      ci.pLibraryInfo = &libraries;
   }
   VK_CHECK(vkCreateRayTracingPipelinesKHR_(dev, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                            1, &ci, NULL, &pipeline));
   vkDestroyPipeline(dev, hits, NULL);
   return pipeline;
}

/* Trace one ray per hit group. */
static void
trace(VkPipeline pipeline, VkDeviceAddress scene, uint32_t results[KINDS])
{
   const uint32_t size = rt_props.shaderGroupHandleSize;
   const uint32_t stride = ALIGN_UP(size, rt_props.shaderGroupHandleAlignment);
   const uint32_t align = rt_props.shaderGroupBaseAlignment;
   const uint32_t hit = 2 * ALIGN_UP(stride, align);
   uint8_t handles[GROUP_COUNT * 64];
   REQUIRE(GROUP_COUNT * size <= sizeof(handles));
   VK_CHECK(vkGetRayTracingShaderGroupHandlesKHR_(
      dev, pipeline, 0, GROUP_COUNT, GROUP_COUNT * size, handles));

   struct buffer sbt =
      create_buffer(align + hit + KINDS * stride,
                    VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR);
   const VkDeviceAddress start = ALIGN_UP(sbt.address, align);
   uint8_t *table = (uint8_t *)sbt.map + (start - sbt.address);
   for (unsigned g = 0; g < GROUP_COUNT; ++g) {
      const uint32_t at = g < GROUP_HIT ? g * ALIGN_UP(stride, align)
                                        : hit + (g - GROUP_HIT) * stride;
      memcpy(table + at, handles + g * size, size);
   }

   struct buffer out = create_buffer(KINDS * sizeof(uint32_t),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   memset(out.map, 0xff, KINDS * sizeof(uint32_t));
   const struct push push = {scene, out.address};
   const VkStridedDeviceAddressRegionKHR none = {0};
   begin();
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
   vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0,
                      sizeof(push), &push);
   vkCmdTraceRaysKHR_(
      cmd, &(VkStridedDeviceAddressRegionKHR){start, stride, stride},
      &(VkStridedDeviceAddressRegionKHR){start + hit / 2, stride, stride},
      &(VkStridedDeviceAddressRegionKHR){start + hit, stride, KINDS * stride},
      &none, KINDS, 1, 1);
   submit();
   memcpy(results, out.map, KINDS * sizeof(uint32_t));
   destroy_buffer(&out);
   destroy_buffer(&sbt);
}

static void
check(VkDeviceAddress scene, bool shared, bool library, uint32_t depth)
{
   char what[96];
   snprintf(what, sizeof(what), "%s%s, recursion depth %u",
            shared ? "shared intersection shader"
                   : "control: an intersection shader per group",
            library ? ", from a library" : "", depth);
   bool ok = true;
   for (unsigned first = 0; first < KINDS; ++first) {
      uint32_t results[KINDS];
      VkPipeline pipeline = create_pipeline(shared, library, depth, first);
      trace(pipeline, scene, results);
      vkDestroyPipeline(dev, pipeline, NULL);
      for (unsigned i = 0; i < KINDS; ++i) {
         const unsigned k = (first + i) % KINDS;
         if (results[i] == kinds[k].expected)
            continue;
         printf("  group %u, %s: 0x%03x, expected 0x%03x (group 0: %s)\n", i,
                kinds[k].name, results[i], kinds[k].expected, kinds[first].name);
         ok = false;
      }
   }
   printf("%s %s\n", ok ? "PASS" : "FAIL", what);
   failures += !ok;
}

static VkShaderModule
module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule m;
   VK_CHECK(vkCreateShaderModule(dev, &ci, NULL, &m));
   return m;
}

int
main(void)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   VK_CHECK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 1;
   VkResult result = vkEnumeratePhysicalDevices(instance, &count, &physical);
   REQUIRE((result == VK_SUCCESS || result == VK_INCOMPLETE) && count == 1);

   VkPhysicalDeviceDriverProperties driver = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
   };
   as_props = (VkPhysicalDeviceAccelerationStructurePropertiesKHR){
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR,
      .pNext = &driver,
   };
   rt_props = (VkPhysicalDeviceRayTracingPipelinePropertiesKHR){
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR,
      .pNext = &as_props,
   };
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &rt_props,
   };
   vkGetPhysicalDeviceProperties2(physical, &props);
   printf("%s, %s %s\n", props.properties.deviceName, driver.driverName,
          driver.driverInfo);

   VkPhysicalDeviceAccelerationStructureFeaturesKHR as_features = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
   };
   VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_features = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
      .pNext = &as_features,
   };
   VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &rt_features,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &v12,
   };
   vkGetPhysicalDeviceFeatures2(physical, &features);
   if (!rt_features.rayTracingPipeline || !as_features.accelerationStructure ||
       !v12.bufferDeviceAddress) {
      printf("SKIP: no ray tracing pipelines\n");
      return 77;
   }

   /* Enable only what the test uses. */
   as_features = (VkPhysicalDeviceAccelerationStructureFeaturesKHR){
      .sType = as_features.sType,
      .accelerationStructure = true,
   };
   rt_features = (VkPhysicalDeviceRayTracingPipelineFeaturesKHR){
      .sType = rt_features.sType,
      .pNext = &as_features,
      .rayTracingPipeline = true,
   };
   v12 = (VkPhysicalDeviceVulkan12Features){
      .sType = v12.sType,
      .pNext = &rt_features,
      .bufferDeviceAddress = true,
   };
   const char *exts[] = {
      VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
   };
   const float priority = 1;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &v12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = sizeof(exts) / sizeof(exts[0]),
      .ppEnabledExtensionNames = exts,
   };
   VK_CHECK(vkCreateDevice(physical, &dci, NULL, &dev));
#define LOAD(name)                                                             \
   name##_ = (PFN_##name)vkGetDeviceProcAddr(dev, #name);                      \
   REQUIRE(name##_);
   FUNCTIONS(LOAD)
   vkGetDeviceQueue(dev, 0, 0, &queue);

   VkCommandPool pool;
   const VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VK_CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
   const VkPipelineLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){
         VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, sizeof(struct push)},
   };
   VK_CHECK(vkCreatePipelineLayout(dev, &lci, NULL, &layout));
   rgen = module(rt_rgen, sizeof(rt_rgen));
   miss = module(rt_rmiss, sizeof(rt_rmiss));
   chit = module(rt_rchit, sizeof(rt_rchit));
   isec = module(rt_rint, sizeof(rt_rint));
   ahit = module(rt_rahit, sizeof(rt_rahit));

   struct scene box = build_box();
   struct scene scene = build_instances(box.address);
   const uint32_t limit = rt_props.maxRayRecursionDepth;
   const uint32_t depths[] = {1, limit < 4 ? limit : 4};
   for (unsigned shared = 0; shared < 2; ++shared) {
      for (unsigned library = 0; library < 2; ++library) {
         check(scene.address, shared, library, depths[0]);
         if (depths[1] > depths[0])
            check(scene.address, shared, library, depths[1]);
      }
   }

   destroy_scene(&scene);
   destroy_scene(&box);
   const VkShaderModule modules[] = {rgen, miss, chit, isec, ahit};
   for (unsigned i = 0; i < sizeof(modules) / sizeof(modules[0]); ++i)
      vkDestroyShaderModule(dev, modules[i], NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   printf("%s: %u failure(s)\n", failures ? "FAIL" : "PASS", failures);
   return failures ? 1 : 0;
}
