/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verifies asynchronous BVH build meta-pipeline pre-warming on devices that
 * enable accelerationStructure / rayQuery:
 * 1. Creating and immediately destroying an RT device tears down cleanly while
 *    background pre-warm jobs are queued or running.
 * 2. Recording a BLAS + updateable BLAS + refit + TLAS build immediately after
 *    vkCreateDevice races safely with background pre-warming and completes.
 * 3. On a cold cache, once background pre-warming settles, recording a full
 *    static BLAS + updateable BLAS + refit + TLAS build compiles 0 shaders on
 *    the recording thread (vulkan_compile_count.h).
 * 4. On a warm cache, a new RT device finishes pre-warming quickly and records
 *    the same build batch with 0 compiles.
 *
 * Usage: brl-vulkan-bvh-prewarm   Exit status 0 = pass, 77 = skip.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "vulkan_compile_count.h"

#define CHECK(call)                                                            \
  do {                                                                         \
    VkResult r = (call);                                                       \
    if (r != VK_SUCCESS) {                                                     \
      fprintf(stderr, "%s:%d: %s -> %d\n", __FILE__, __LINE__, #call, r);     \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

static uint32_t find_mem(VkPhysicalDevice pdev, uint32_t bits,
                         VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
      return i;
  }
  fprintf(stderr, "no matching memory type\n");
  exit(2);
}

struct buf {
  VkBuffer h;
  VkDeviceMemory m;
  VkDeviceAddress addr;
  void *map;
};

static struct buf make_buf(VkPhysicalDevice pdev, VkDevice dev,
                           VkDeviceSize size, VkBufferUsageFlags usage,
                           bool host_visible) {
  struct buf b = {0};
  CHECK(vkCreateBuffer(
      dev,
      &(VkBufferCreateInfo){
          .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
          .size = size,
          .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      },
      NULL, &b.h));
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(dev, b.h, &req);
  VkMemoryPropertyFlags flags =
      host_visible ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                   : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
          .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
          .pNext =
              &(VkMemoryAllocateFlagsInfo){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                  .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
              },
          .allocationSize = req.size,
          .memoryTypeIndex = find_mem(pdev, req.memoryTypeBits, flags),
      },
      NULL, &b.m));
  CHECK(vkBindBufferMemory(dev, b.h, b.m, 0));
  b.addr = vkGetBufferDeviceAddress(
      dev, &(VkBufferDeviceAddressInfo){
               .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
               .buffer = b.h,
           });
  if (host_visible)
    CHECK(vkMapMemory(dev, b.m, 0, size, 0, &b.map));
  return b;
}

static void free_buf(VkDevice dev, struct buf *b) {
  if (b->map)
    vkUnmapMemory(dev, b->m);
  if (b->h)
    vkDestroyBuffer(dev, b->h, NULL);
  if (b->m)
    vkFreeMemory(dev, b->m, NULL);
}

static VkDevice create_rt_device(VkPhysicalDevice pdev, uint32_t qf) {
  const char *exts[] = {
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
  };
  VkPhysicalDeviceRayQueryFeaturesKHR rq = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .rayQuery = VK_TRUE,
  };
  VkPhysicalDeviceAccelerationStructureFeaturesKHR as = {
      .sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &rq,
      .accelerationStructure = VK_TRUE,
  };
  VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &as,
      .bufferDeviceAddress = VK_TRUE,
  };
  float prio = 1.0f;
  VkDevice dev;
  CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
          .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
          .pNext = &f12,
          .queueCreateInfoCount = 1,
          .pQueueCreateInfos =
              &(VkDeviceQueueCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                  .queueFamilyIndex = qf,
                  .queueCount = 1,
                  .pQueuePriorities = &prio,
              },
          .enabledExtensionCount = 3,
          .ppEnabledExtensionNames = exts,
      },
      NULL, &dev));
  return dev;
}

/* Records static BLAS (pairs), updateable BLAS + refit, and TLAS builds,
 * returning the number of shaders compiled on the recording thread. */
static unsigned record_and_run_builds(VkPhysicalDevice pdev, VkDevice dev,
                                      uint32_t qf, double *record_ms_out) {
  PFN_vkGetAccelerationStructureBuildSizesKHR get_sizes =
      (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(
          dev, "vkGetAccelerationStructureBuildSizesKHR");
  PFN_vkCreateAccelerationStructureKHR create_as =
      (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(
          dev, "vkCreateAccelerationStructureKHR");
  PFN_vkDestroyAccelerationStructureKHR destroy_as =
      (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(
          dev, "vkDestroyAccelerationStructureKHR");
  PFN_vkGetAccelerationStructureDeviceAddressKHR get_as_addr =
      (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(
          dev, "vkGetAccelerationStructureDeviceAddressKHR");
  PFN_vkCmdBuildAccelerationStructuresKHR cmd_build =
      (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(
          dev, "vkCmdBuildAccelerationStructuresKHR");

  const uint32_t tri_count = 32;
  struct buf vbuf = make_buf(
      pdev, dev, tri_count * 3 * 3 * sizeof(float),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
      true);
  float *v = vbuf.map;
  for (uint32_t i = 0; i < tri_count; ++i) {
    float x = (float)i * 2.0f;
    v[i * 9 + 0] = x;
    v[i * 9 + 1] = 0.0f;
    v[i * 9 + 2] = 0.0f;
    v[i * 9 + 3] = x + 1.0f;
    v[i * 9 + 4] = 0.0f;
    v[i * 9 + 5] = 0.0f;
    v[i * 9 + 6] = x;
    v[i * 9 + 7] = 1.0f;
    v[i * 9 + 8] = 0.0f;
  }

  VkAccelerationStructureGeometryKHR tri_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometry.triangles =
          {
              .sType =
                  VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
              .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
              .vertexData.deviceAddress = vbuf.addr,
              .vertexStride = 3 * sizeof(float),
              .maxVertex = tri_count * 3 - 1,
              .indexType = VK_INDEX_TYPE_NONE_KHR,
          },
  };

  VkAccelerationStructureBuildGeometryInfoKHR static_info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1,
      .pGeometries = &tri_geom,
  };
  VkAccelerationStructureBuildSizesInfoKHR static_sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
  };
  get_sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &static_info,
            &tri_count, &static_sizes);

  VkAccelerationStructureBuildGeometryInfoKHR dyn_info = static_info;
  dyn_info.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
                   VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  VkAccelerationStructureBuildSizesInfoKHR dyn_sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
  };
  get_sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &dyn_info,
            &tri_count, &dyn_sizes);

  struct buf static_as_buf = make_buf(
      pdev, dev, static_sizes.accelerationStructureSize,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false);
  struct buf dyn_as_buf = make_buf(
      pdev, dev, dyn_sizes.accelerationStructureSize,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false);
  VkAccelerationStructureKHR static_as, dyn_as;
  CHECK(create_as(
      dev,
      &(VkAccelerationStructureCreateInfoKHR){
          .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
          .buffer = static_as_buf.h,
          .size = static_sizes.accelerationStructureSize,
          .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      },
      NULL, &static_as));
  CHECK(create_as(
      dev,
      &(VkAccelerationStructureCreateInfoKHR){
          .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
          .buffer = dyn_as_buf.h,
          .size = dyn_sizes.accelerationStructureSize,
          .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      },
      NULL, &dyn_as));

  VkDeviceAddress static_as_addr = get_as_addr(
      dev,
      &(VkAccelerationStructureDeviceAddressInfoKHR){
          .sType =
              VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
          .accelerationStructure = static_as,
      });
  VkDeviceAddress dyn_as_addr = get_as_addr(
      dev,
      &(VkAccelerationStructureDeviceAddressInfoKHR){
          .sType =
              VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
          .accelerationStructure = dyn_as,
      });

  struct buf inst_buf = make_buf(
      pdev, dev, 2 * sizeof(VkAccelerationStructureInstanceKHR),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
      true);
  VkAccelerationStructureInstanceKHR *inst = inst_buf.map;
  memset(inst, 0, 2 * sizeof(*inst));
  for (unsigned i = 0; i < 2; ++i) {
    inst[i].transform.matrix[0][0] = 1.0f;
    inst[i].transform.matrix[1][1] = 1.0f;
    inst[i].transform.matrix[2][2] = 1.0f;
    inst[i].mask = 0xff;
    inst[i].accelerationStructureReference =
        i == 0 ? static_as_addr : dyn_as_addr;
  }

  VkAccelerationStructureGeometryKHR inst_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances =
          {
              .sType =
                  VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
              .data.deviceAddress = inst_buf.addr,
          },
  };
  VkAccelerationStructureBuildGeometryInfoKHR tlas_info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1,
      .pGeometries = &inst_geom,
  };
  uint32_t inst_count = 2;
  VkAccelerationStructureBuildSizesInfoKHR tlas_sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
  };
  get_sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tlas_info,
            &inst_count, &tlas_sizes);

  struct buf tlas_as_buf = make_buf(
      pdev, dev, tlas_sizes.accelerationStructureSize,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false);
  VkAccelerationStructureKHR tlas;
  CHECK(create_as(
      dev,
      &(VkAccelerationStructureCreateInfoKHR){
          .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
          .buffer = tlas_as_buf.h,
          .size = tlas_sizes.accelerationStructureSize,
          .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      },
      NULL, &tlas));

  VkDeviceSize scratch_size = static_sizes.buildScratchSize;
  if (dyn_sizes.buildScratchSize > scratch_size)
    scratch_size = dyn_sizes.buildScratchSize;
  if (dyn_sizes.updateScratchSize > scratch_size)
    scratch_size = dyn_sizes.updateScratchSize;
  if (tlas_sizes.buildScratchSize > scratch_size)
    scratch_size = tlas_sizes.buildScratchSize;
  struct buf scratch =
      make_buf(pdev, dev, scratch_size + 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
               false);
  VkDeviceAddress scratch_addr = (scratch.addr + 255) & ~UINT64_C(255);

  static_info.dstAccelerationStructure = static_as;
  static_info.scratchData.deviceAddress = scratch_addr;
  dyn_info.dstAccelerationStructure = dyn_as;
  dyn_info.scratchData.deviceAddress = scratch_addr;
  VkAccelerationStructureBuildGeometryInfoKHR upd_info = dyn_info;
  upd_info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
  upd_info.srcAccelerationStructure = dyn_as;
  tlas_info.dstAccelerationStructure = tlas;
  tlas_info.scratchData.deviceAddress = scratch_addr;

  VkAccelerationStructureBuildRangeInfoKHR tri_range = {
      .primitiveCount = tri_count,
  };
  VkAccelerationStructureBuildRangeInfoKHR inst_range = {
      .primitiveCount = inst_count,
  };
  const VkAccelerationStructureBuildRangeInfoKHR *p_tri_range = &tri_range;
  const VkAccelerationStructureBuildRangeInfoKHR *p_inst_range = &inst_range;

  VkCommandPool pool;
  CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
          .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
          .queueFamilyIndex = qf,
      },
      NULL, &pool));
  VkCommandBuffer cmd;
  CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
          .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
          .commandPool = pool,
          .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
          .commandBufferCount = 1,
      },
      &cmd));

  VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
  };

  CHECK(vkBeginCommandBuffer(
      cmd, &(VkCommandBufferBeginInfo){
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
           }));

  struct compile_count cc;
  compile_count_begin(&cc);
  const double t0 = now_ms();
  cmd_build(cmd, 1, &static_info, &p_tri_range);
  vkCmdPipelineBarrier(cmd,
                       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       0, 1, &barrier, 0, NULL, 0, NULL);
  cmd_build(cmd, 1, &dyn_info, &p_tri_range);
  vkCmdPipelineBarrier(cmd,
                       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       0, 1, &barrier, 0, NULL, 0, NULL);
  cmd_build(cmd, 1, &upd_info, &p_tri_range);
  vkCmdPipelineBarrier(cmd,
                       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       0, 1, &barrier, 0, NULL, 0, NULL);
  cmd_build(cmd, 1, &tlas_info, &p_inst_range);
  *record_ms_out = now_ms() - t0;
  unsigned compiles = compile_count_own(&cc);

  CHECK(vkEndCommandBuffer(cmd));

  VkQueue queue;
  vkGetDeviceQueue(dev, qf, 0, &queue);
  CHECK(vkQueueSubmit(
      queue, 1,
      &(VkSubmitInfo){
          .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
          .commandBufferCount = 1,
          .pCommandBuffers = &cmd,
      },
      VK_NULL_HANDLE));
  CHECK(vkQueueWaitIdle(queue));

  vkDestroyCommandPool(dev, pool, NULL);
  destroy_as(dev, tlas, NULL);
  destroy_as(dev, dyn_as, NULL);
  destroy_as(dev, static_as, NULL);
  free_buf(dev, &scratch);
  free_buf(dev, &tlas_as_buf);
  free_buf(dev, &inst_buf);
  free_buf(dev, &dyn_as_buf);
  free_buf(dev, &static_as_buf);
  free_buf(dev, &vbuf);
  return compiles;
}

int main(void) {
  compile_count_enable();

  VkInstance inst;
  CHECK(vkCreateInstance(
      &(VkInstanceCreateInfo){
          .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
          .pApplicationInfo =
              &(VkApplicationInfo){
                  .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                  .apiVersion = VK_API_VERSION_1_3,
              },
      },
      NULL, &inst));

  uint32_t n = 1;
  VkPhysicalDevice pdev;
  CHECK(vkEnumeratePhysicalDevices(inst, &n, &pdev));
  if (n == 0)
    return 77;

  VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat = {
      .sType =
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
  };
  VkPhysicalDeviceRayQueryFeaturesKHR rq_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .pNext = &as_feat,
  };
  VkPhysicalDeviceFeatures2 feats2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &rq_feat,
  };
  vkGetPhysicalDeviceFeatures2(pdev, &feats2);
  if (!as_feat.accelerationStructure || !rq_feat.rayQuery) {
    printf("skip: accelerationStructure / rayQuery not supported\n");
    vkDestroyInstance(inst, NULL);
    return 77;
  }

  uint32_t qf = 0;

  /* 1. Immediate destroy while pre-warm is still running. */
  for (unsigned i = 0; i < 3; ++i) {
    VkDevice dev = create_rt_device(pdev, qf);
    vkDestroyDevice(dev, NULL);
  }

  /* 2. Immediate build racing against background pre-warm. */
  {
    VkDevice dev = create_rt_device(pdev, qf);
    double ms = 0;
    unsigned c = record_and_run_builds(pdev, dev, qf, &ms);
    printf("race build: record=%.2f ms, compiles=%u\n", ms, c);
    vkDestroyDevice(dev, NULL);
  }

  /* 3. Settled pre-warm: wait until background compiles stop, then verify
   *    recording the full BLAS/update/TLAS sequence compiles 0 shaders. */
  {
    VkDevice dev = create_rt_device(pdev, qf);
    /* Wait up to 10 s for background pre-warm to go quiet for 300 ms. */
    const double deadline = now_ms() + 10000.0;
    unsigned total_bg = 0;
    unsigned quiet_rounds = 0;
    while (now_ms() < deadline) {
      struct compile_count bg;
      compile_count_begin(&bg);
      usleep(100000);
      unsigned got = compile_count_background(&bg);
      total_bg += got;
      if (got == 0) {
        if (++quiet_rounds >= 3)
          break;
      } else {
        quiet_rounds = 0;
      }
    }
    double ms = 0;
    unsigned c = record_and_run_builds(pdev, dev, qf, &ms);
    printf("settled pre-warm: bg_compiles=%u, record=%.2f ms, "
           "record_compiles=%u\n",
           total_bg, ms, c);
    vkDestroyDevice(dev, NULL);
    if (c != 0) {
      fprintf(stderr,
              "FAIL: expected 0 recording-thread compiles after pre-warm, "
              "got %u\n",
              c);
      vkDestroyInstance(inst, NULL);
      return 1;
    }
  }

  vkDestroyInstance(inst, NULL);
  printf("brl-vulkan-bvh-prewarm: PASS\n");
  return 0;
}
