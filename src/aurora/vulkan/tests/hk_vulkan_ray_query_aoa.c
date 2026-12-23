/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * End-to-end Vulkan test for arrays of arrays of ray queries (issue #3986):
 *   - compute shader with rayQueryEXT q[2][2] (constant indices, all 4 live)
 *   - compute shader with rayQueryEXT q[2][3] (dynamic loop indices, all 6 live)
 *   - graphics pipeline with TES q[2][2] (const) + GS q[2][3] (dynamic)
 *
 * Usage: hk-vulkan-ray-query-aoa [--shim]
 * Exit status: 0 = pass, 1 = fail, 77 = no supported Apple GPU.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_ray_query_aoa_comp_const.spv.h"
#include "hk_vulkan_ray_query_aoa_comp_dyn.spv.h"
#include "hk_vulkan_ray_query_aoa_vert.spv.h"
#include "hk_vulkan_ray_query_aoa_tesc.spv.h"
#include "hk_vulkan_ray_query_aoa_tese_aoa.spv.h"
#include "hk_vulkan_ray_query_aoa_geom_aoa.spv.h"
#include "hk_vulkan_ray_query_aoa_frag.spv.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         printf("FAIL line %d: %s = %d\nFAIL\n", __LINE__, #call, r_);         \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define TIMEOUT_NS    UINT64_C(20000000000)
#define NUM_LANES     32u

struct push {
   uint64_t scene;
   uint32_t seed;
};

struct buffer {
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkDeviceAddress address;
   void *map;
};

static VkPhysicalDevice pdev;
static VkDevice dev;

static VkDeviceMemory
allocate(const VkMemoryRequirements *req, VkMemoryPropertyFlags flags,
         bool address)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t type = 0;
   while (type < mp.memoryTypeCount &&
          (!(req->memoryTypeBits & (1u << type)) ||
           (mp.memoryTypes[type].propertyFlags & flags) != flags))
      ++type;
   if (type == mp.memoryTypeCount) {
      printf("FAIL no memory type with flags 0x%x\nFAIL\n", flags);
      exit(1);
   }
   const VkMemoryAllocateFlagsInfo flags_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(dev,
                          &(VkMemoryAllocateInfo){
                             .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                             .pNext = address ? &flags_info : NULL,
                             .allocationSize = req->size,
                             .memoryTypeIndex = type,
                          },
                          NULL, &memory));
   return memory;
}

static struct buffer
create_buffer(VkDeviceSize size, VkBufferUsageFlags usage)
{
   struct buffer b;
   CHECK(vkCreateBuffer(
      dev,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = size,
         .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      },
      NULL, &b.buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, b.buffer, &req);
   b.memory = allocate(&req,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       true);
   CHECK(vkBindBufferMemory(dev, b.buffer, b.memory, 0));
   CHECK(vkMapMemory(dev, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map));
   memset(b.map, 0, size);
   b.address = vkGetBufferDeviceAddress(
      dev, &(VkBufferDeviceAddressInfo){
              .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
              .buffer = b.buffer,
           });
   return b;
}

static void
begin(VkCommandBuffer cmd)
{
   CHECK(vkResetCommandBuffer(cmd, 0));
   CHECK(vkBeginCommandBuffer(
      cmd, &(VkCommandBufferBeginInfo){
              .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
           }));
}

static void
submit(VkQueue queue, VkCommandBuffer cmd)
{
   VkFence fence;
   CHECK(vkCreateFence(dev,
                       &(VkFenceCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                       },
                       NULL, &fence));
   CHECK(vkQueueSubmit(queue, 1,
                       &(VkSubmitInfo){
                          .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                          .commandBufferCount = 1,
                          .pCommandBuffers = &cmd,
                       },
                       fence));
   CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, TIMEOUT_NS));
   vkDestroyFence(dev, fence, NULL);
}

static void
memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage,
               VkAccessFlags2 src, VkPipelineStageFlags2 dst_stage,
               VkAccessFlags2 dst)
{
   vkCmdPipelineBarrier2(
      cmd, &(VkDependencyInfo){
              .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
              .memoryBarrierCount = 1,
              .pMemoryBarriers =
                 &(VkMemoryBarrier2){
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask = src_stage,
                    .srcAccessMask = src,
                    .dstStageMask = dst_stage,
                    .dstAccessMask = dst,
                 },
           });
}

#define GET(name) PFN_##name name##_ = (PFN_##name)vkGetDeviceProcAddr(dev, #name)

static VkDeviceAddress
build_accel(VkCommandBuffer cmd, VkAccelerationStructureTypeKHR type,
            const VkAccelerationStructureGeometryKHR *geometry,
            uint32_t prim_count)
{
   GET(vkGetAccelerationStructureBuildSizesKHR);
   GET(vkCreateAccelerationStructureKHR);
   GET(vkGetAccelerationStructureDeviceAddressKHR);
   GET(vkCmdBuildAccelerationStructuresKHR);

   VkAccelerationStructureBuildGeometryInfoKHR build = {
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
      dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &prim_count,
      &sizes);

   struct buffer backing = create_buffer(
      sizes.accelerationStructureSize,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   struct buffer scratch = create_buffer(
      sizes.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   VkDeviceAddress scratch_addr = (scratch.address + 255) & ~UINT64_C(255);

   VkAccelerationStructureKHR as;
   CHECK(vkCreateAccelerationStructureKHR_(
      dev,
      &(VkAccelerationStructureCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
         .buffer = backing.buffer,
         .size = sizes.accelerationStructureSize,
         .type = type,
      },
      NULL, &as));

   build.dstAccelerationStructure = as;
   build.scratchData.deviceAddress = scratch_addr;
   const VkAccelerationStructureBuildRangeInfoKHR range = {
      .primitiveCount = prim_count,
   };
   const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range;
   vkCmdBuildAccelerationStructuresKHR_(cmd, 1, &build, &ranges);

   return vkGetAccelerationStructureDeviceAddressKHR_(
      dev, &(VkAccelerationStructureDeviceAddressInfoKHR){
              .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
              .accelerationStructure = as,
           });
}

static VkDeviceAddress
build_scene(VkQueue queue, VkCommandBuffer cmd)
{
   /* 5 triangles at x-bands 0..4 with depths z = 1..5. Band 5 is empty. */
   float verts[5 * 9];
   for (unsigned k = 0; k < 5; ++k) {
      float x = (float)k;
      float z = (float)(k + 1);
      float *v = &verts[k * 9];
      v[0] = x + 0.05f; v[1] = -1.0f; v[2] = z;
      v[3] = x + 0.95f; v[4] = -1.0f; v[5] = z;
      v[6] = x + 0.50f; v[7] =  2.0f; v[8] = z;
   }
   struct buffer vbuf = create_buffer(
      sizeof(verts),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
   memcpy(vbuf.map, verts, sizeof(verts));

   const VkAccelerationStructureGeometryKHR blas_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometry.triangles = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = vbuf.address,
         .vertexStride = 12,
         .maxVertex = 14,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };

   begin(cmd);
   VkDeviceAddress blas =
      build_accel(cmd, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                  &blas_geom, 5);
   memory_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                  VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

   VkAccelerationStructureInstanceKHR inst = {
      .transform.matrix = {
         {1, 0, 0, 0},
         {0, 1, 0, 0},
         {0, 0, 1, 0},
      },
      .mask = 0xff,
      .flags = VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR,
      .accelerationStructureReference = blas,
   };
   struct buffer ibuf = create_buffer(
      sizeof(inst),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
   memcpy(ibuf.map, &inst, sizeof(inst));

   const VkAccelerationStructureGeometryKHR tlas_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = ibuf.address,
      },
   };
   VkDeviceAddress tlas =
      build_accel(cmd, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                  &tlas_geom, 1);
   memory_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
   CHECK(vkEndCommandBuffer(cmd));
   submit(queue, cmd);
   return tlas;
}

static VkShaderModule
create_module(const uint32_t *code, size_t size)
{
   VkShaderModule mod;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size,
         .pCode = code,
      },
      NULL, &mod));
   return mod;
}

static uint32_t
expected_band_code(uint32_t band)
{
   return band < 5u ? ((1u << 16) | (band + 1u)) : 0u;
}

int
main(int argc, char **argv)
{
   bool shim = false;
   for (int i = 1; i < argc; ++i) {
      if (strcmp(argv[i], "--shim") == 0)
         shim = true;
   }

   VkInstance instance;
   CHECK(vkCreateInstance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo =
            &(VkApplicationInfo){
               .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
               .apiVersion = VK_API_VERSION_1_3,
            },
      },
      NULL, &instance));

   uint32_t n = 0;
   CHECK(vkEnumeratePhysicalDevices(instance, &n, NULL));
   VkPhysicalDevice *devs = calloc(n, sizeof(*devs));
   CHECK(vkEnumeratePhysicalDevices(instance, &n, devs));

   VkPhysicalDeviceProperties props = {0};
   for (uint32_t i = 0; i < n; ++i) {
      vkGetPhysicalDeviceProperties(devs[i], &props);
      if (props.vendorID == 0x106b) {
         pdev = devs[i];
         break;
      }
   }
   free(devs);
   if (!pdev) {
      printf("no Apple GPU\n");
      return 77;
   }
   printf("GPU: %s\n", props.deviceName);

   VkPhysicalDeviceRayQueryFeaturesKHR rq_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &rq_feat,
   };
   VkPhysicalDeviceVulkan12Features v12_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &as_feat,
   };
   VkPhysicalDeviceVulkan13Features v13_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &v12_feat,
   };
   VkPhysicalDeviceFeatures2 feat2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &v13_feat,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &feat2);
   if (!rq_feat.rayQuery || !as_feat.accelerationStructure ||
       !feat2.features.tessellationShader || !feat2.features.geometryShader) {
      printf("rayQuery/tess/geom not supported\n");
      return 77;
   }

   uint32_t qcount = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qcount, NULL);
   VkQueueFamilyProperties *qprops = calloc(qcount, sizeof(*qprops));
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qcount, qprops);
   uint32_t qfam = UINT32_MAX;
   for (uint32_t i = 0; i < qcount; ++i) {
      if ((qprops[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
          (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
         qfam = i;
         break;
      }
   }
   free(qprops);
   if (qfam == UINT32_MAX) {
      printf("no graphics+compute queue\n");
      return 77;
   }

   const char *exts[] = {
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
   };
   const float prio = 1.0f;
   VkPhysicalDeviceRayQueryFeaturesKHR en_rq = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .rayQuery = VK_TRUE,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR en_as = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &en_rq,
      .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features en_v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &en_as,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features en_v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &en_v12,
      .dynamicRendering = VK_TRUE,
      .synchronization2 = VK_TRUE,
   };
   VkPhysicalDeviceFeatures en_core = {
      .tessellationShader = VK_TRUE,
      .geometryShader = VK_TRUE,
      .shaderInt64 = feat2.features.shaderInt64,
   };
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &en_v13,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueFamilyIndex = qfam,
               .queueCount = 1,
               .pQueuePriorities = &prio,
            },
         .enabledExtensionCount = ARRAY_SIZE(exts),
         .ppEnabledExtensionNames = exts,
         .pEnabledFeatures = &en_core,
      },
      NULL, &dev));

   VkQueue queue;
   vkGetDeviceQueue(dev, qfam, 0, &queue);

   VkCommandPool pool;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = qfam,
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

   VkDeviceAddress tlas = shim ? UINT64_C(0x100000000) : build_scene(queue, cmd);

   /* Compute descriptor set (1 SSBO) + layout */
   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings =
            &(VkDescriptorSetLayoutBinding){
               .binding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               .descriptorCount = 1,
               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            },
      },
      NULL, &dsl));

   VkPipelineLayout comp_layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){
               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
               .size = sizeof(struct push),
            },
      },
      NULL, &comp_layout));

   VkDescriptorPool dpool;
   CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 1,
         .pPoolSizes =
            &(VkDescriptorPoolSize){
               .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               .descriptorCount = 1,
            },
      },
      NULL, &dpool));

   VkDescriptorSet dset;
   CHECK(vkAllocateDescriptorSets(
      dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &dset));

   struct buffer out_buf =
      create_buffer(NUM_LANES * 6 * sizeof(uint32_t),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   vkUpdateDescriptorSets(
      dev, 1,
      &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo =
            &(VkDescriptorBufferInfo){
               .buffer = out_buf.buffer,
               .range = VK_WHOLE_SIZE,
            },
      },
      0, NULL);

   unsigned failed = 0;

   /* Case 1: Compute q[2][2] constant indices */
   {
      printf("compute q[2][2] const: ");
      fflush(stdout);
      VkShaderModule mod =
         create_module(comp_const_spv, sizeof(comp_const_spv));
      VkPipeline pipe;
      CHECK(vkCreateComputePipelines(
         dev, VK_NULL_HANDLE, 1,
         &(VkComputePipelineCreateInfo){
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               .stage = VK_SHADER_STAGE_COMPUTE_BIT,
               .module = mod,
               .pName = "main",
            },
            .layout = comp_layout,
         },
         NULL, &pipe));
      vkDestroyShaderModule(dev, mod, NULL);

      memset(out_buf.map, 0xee, NUM_LANES * 4 * sizeof(uint32_t));
      struct push pc = {.scene = tlas, .seed = 0};
      begin(cmd);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_layout,
                              0, 1, &dset, 0, NULL);
      vkCmdPushConstants(cmd, comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(pc), &pc);
      vkCmdDispatch(cmd, 1, 1, 1);
      memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
      CHECK(vkEndCommandBuffer(cmd));

      if (shim) {
         printf("recorded\n");
      } else {
         submit(queue, cmd);
         const uint32_t *got = out_buf.map;
         const uint32_t want[4] = {
            expected_band_code(0), expected_band_code(5),
            expected_band_code(2), expected_band_code(4),
         };
         bool ok = true;
         for (uint32_t tid = 0; tid < NUM_LANES && ok; ++tid) {
            for (uint32_t e = 0; e < 4; ++e) {
               if (got[tid * 4 + e] != want[e]) {
                  printf("FAIL lane %u elem %u: got 0x%08x want 0x%08x\n",
                         tid, e, got[tid * 4 + e], want[e]);
                  ok = false;
                  break;
               }
            }
         }
         if (ok)
            printf("ok\n");
         failed += !ok;
      }
      vkDestroyPipeline(dev, pipe, NULL);
   }

   /* Case 2: Compute q[2][3] dynamic loop indices */
   {
      printf("compute q[2][3] dynamic: ");
      fflush(stdout);
      VkShaderModule mod = create_module(comp_dyn_spv, sizeof(comp_dyn_spv));
      VkPipeline pipe;
      CHECK(vkCreateComputePipelines(
         dev, VK_NULL_HANDLE, 1,
         &(VkComputePipelineCreateInfo){
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               .stage = VK_SHADER_STAGE_COMPUTE_BIT,
               .module = mod,
               .pName = "main",
            },
            .layout = comp_layout,
         },
         NULL, &pipe));
      vkDestroyShaderModule(dev, mod, NULL);

      memset(out_buf.map, 0xee, NUM_LANES * 6 * sizeof(uint32_t));
      struct push pc = {.scene = tlas, .seed = 0};
      begin(cmd);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_layout,
                              0, 1, &dset, 0, NULL);
      vkCmdPushConstants(cmd, comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(pc), &pc);
      vkCmdDispatch(cmd, 1, 1, 1);
      memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
      CHECK(vkEndCommandBuffer(cmd));

      if (shim) {
         printf("recorded\n");
      } else {
         submit(queue, cmd);
         const uint32_t *got = out_buf.map;
         bool ok = true;
         for (uint32_t tid = 0; tid < NUM_LANES && ok; ++tid) {
            for (uint32_t r = 0; r < 2 && ok; ++r) {
               for (uint32_t c = 0; c < 3; ++c) {
                  uint32_t idx = tid * 6 + r * 3 + c;
                  uint32_t want = expected_band_code((r * 3 + c + tid) % 6);
                  if (got[idx] != want) {
                     printf("FAIL lane %u [%u][%u]: got 0x%08x want 0x%08x\n",
                            tid, r, c, got[idx], want);
                     ok = false;
                     break;
                  }
               }
            }
         }
         if (ok)
            printf("ok\n");
         failed += !ok;
      }
      vkDestroyPipeline(dev, pipe, NULL);
   }

   /* Case 3: Graphics TES q[2][2] const + GS q[2][3] dynamic */
   {
      printf("graphics tese q[2][2] + geom q[2][3]: ");
      fflush(stdout);
      VkPipelineLayout gfx_layout;
      CHECK(vkCreatePipelineLayout(
         dev,
         &(VkPipelineLayoutCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges =
               &(VkPushConstantRange){
                  .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
                  .size = sizeof(struct push),
               },
         },
         NULL, &gfx_layout));

      VkShaderModule mods[5] = {
         create_module(vert_spv, sizeof(vert_spv)),
         create_module(tesc_spv, sizeof(tesc_spv)),
         create_module(tese_aoa_spv, sizeof(tese_aoa_spv)),
         create_module(geom_aoa_spv, sizeof(geom_aoa_spv)),
         create_module(frag_spv, sizeof(frag_spv)),
      };
      const VkPipelineShaderStageCreateInfo stages[5] = {
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = mods[0], .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, .module = mods[1], .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, .module = mods[2], .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_GEOMETRY_BIT, .module = mods[3], .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = mods[4], .pName = "main"},
      };

      const VkFormat color_fmt = VK_FORMAT_R32G32_UINT;
      const VkViewport vp = {.width = 2, .height = 2, .maxDepth = 1};
      const VkRect2D sc = {.extent = {2, 2}};
      VkPipeline pipe;
      CHECK(vkCreateGraphicsPipelines(
         dev, VK_NULL_HANDLE, 1,
         &(VkGraphicsPipelineCreateInfo){
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext =
               &(VkPipelineRenderingCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                  .colorAttachmentCount = 1,
                  .pColorAttachmentFormats = &color_fmt,
               },
            .stageCount = ARRAY_SIZE(stages),
            .pStages = stages,
            .pVertexInputState =
               &(VkPipelineVertexInputStateCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
               },
            .pInputAssemblyState =
               &(VkPipelineInputAssemblyStateCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                  .topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
               },
            .pTessellationState =
               &(VkPipelineTessellationStateCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
                  .patchControlPoints = 3,
               },
            .pViewportState =
               &(VkPipelineViewportStateCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                  .viewportCount = 1,
                  .pViewports = &vp,
                  .scissorCount = 1,
                  .pScissors = &sc,
               },
            .pRasterizationState =
               &(VkPipelineRasterizationStateCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                  .polygonMode = VK_POLYGON_MODE_FILL,
                  .cullMode = VK_CULL_MODE_NONE,
                  .lineWidth = 1.0f,
               },
            .pMultisampleState =
               &(VkPipelineMultisampleStateCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                  .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
               },
            .pColorBlendState =
               &(VkPipelineColorBlendStateCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                  .attachmentCount = 1,
                  .pAttachments =
                     &(VkPipelineColorBlendAttachmentState){
                        .colorWriteMask = 0xf,
                     },
               },
            .layout = gfx_layout,
         },
         NULL, &pipe));
      for (unsigned i = 0; i < ARRAY_SIZE(mods); ++i)
         vkDestroyShaderModule(dev, mods[i], NULL);

      VkImage img;
      CHECK(vkCreateImage(
         dev,
         &(VkImageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = color_fmt,
            .extent = {2, 2, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
         },
         NULL, &img));
      VkMemoryRequirements req;
      vkGetImageMemoryRequirements(dev, img, &req);
      VkDeviceMemory imem =
         allocate(&req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
      CHECK(vkBindImageMemory(dev, img, imem, 0));

      VkImageView view;
      CHECK(vkCreateImageView(
         dev,
         &(VkImageViewCreateInfo){
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = img,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = color_fmt,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         },
         NULL, &view));

      struct buffer px_buf =
         create_buffer(2 * 2 * 2 * sizeof(uint32_t),
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT);
      memset(px_buf.map, 0, 2 * 2 * 2 * sizeof(uint32_t));

      struct push pc = {.scene = tlas, .seed = 0};
      begin(cmd);
      VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = img,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      vkCmdPipelineBarrier2(
         cmd, &(VkDependencyInfo){
                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                 .imageMemoryBarrierCount = 1,
                 .pImageMemoryBarriers = &bar,
              });
      vkCmdBeginRendering(
         cmd, &(VkRenderingInfo){
                 .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                 .renderArea = {{0, 0}, {2, 2}},
                 .layerCount = 1,
                 .colorAttachmentCount = 1,
                 .pColorAttachments =
                    &(VkRenderingAttachmentInfo){
                       .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                       .imageView = view,
                       .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                       .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                       .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    },
              });
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vkCmdPushConstants(cmd, gfx_layout, VK_SHADER_STAGE_ALL_GRAPHICS, 0,
                         sizeof(pc), &pc);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndRendering(cmd);

      bar.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      bar.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
      bar.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
      bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
      bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
      bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      vkCmdPipelineBarrier2(
         cmd, &(VkDependencyInfo){
                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                 .imageMemoryBarrierCount = 1,
                 .pImageMemoryBarriers = &bar,
              });
      vkCmdCopyImageToBuffer(
         cmd, img, VK_IMAGE_LAYOUT_GENERAL, px_buf.buffer, 1,
         &(VkBufferImageCopy){
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {2, 2, 1},
         });
      memory_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
      CHECK(vkEndCommandBuffer(cmd));

      if (shim) {
         printf("recorded\n");
      } else {
         submit(queue, cmd);
         const uint32_t *px = px_buf.map;
         const uint32_t want_tes = 0x5301u;
         const uint32_t want_gs = 0x054321u;
         if (px[0] != want_tes || px[1] != want_gs) {
            printf("FAIL got (0x%08x, 0x%08x) want (0x%08x, 0x%08x)\n",
                   px[0], px[1], want_tes, want_gs);
            failed++;
         } else {
            printf("ok\n");
         }
      }
      vkDestroyImageView(dev, view, NULL);
      vkDestroyImage(dev, img, NULL);
      vkFreeMemory(dev, imem, NULL);
      vkDestroyPipeline(dev, pipe, NULL);
      vkDestroyPipelineLayout(dev, gfx_layout, NULL);
   }

   printf("%s\n", failed ? "FAIL" : "pass");
   return failed != 0;
}
