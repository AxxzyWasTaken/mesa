/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The compute stream of traces with several ray generation groups (run under
 * the no-op DRM shim, one run per chip).
 *
 * The GPU picks the kernel of the ray generation record the trace names. The
 * short form of that calls the chosen launch through a Stream Link with return
 * (0x3000xxxx). drm/asahi reads the compute streams of M3 and M4 at submit and
 * refuses that link, so there every launch has to be in the stream itself.
 *
 * usage: hk_rt_multi_raygen_device_test calls|inline
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_ray_tracing_pipeline.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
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

/* The ray generation shader, compiled with
 * glslangValidator -V --target-env vulkan1.3 -g0 -x.
 *
 * layout(buffer_reference, std430) buffer Words { uint v[]; };
 * layout(push_constant) uniform Push { Words words; };
 * void main() { words.v[gl_LaunchIDEXT.x] = 1; } */
static const uint32_t raygen_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x0000001c, 0x00000000, 0x00020011,
   0x0000117f, 0x00020011, 0x000014e3, 0x0006000a, 0x5f565053, 0x5f52484b,
   0x5f796172, 0x63617274, 0x00676e69, 0x0006000b, 0x00000001, 0x4c534c47,
   0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001,
   0x0007000f, 0x000014c1, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c,
   0x00000014, 0x00030047, 0x00000007, 0x00000002, 0x00050048, 0x00000007,
   0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000009, 0x00000006,
   0x00000004, 0x00030047, 0x0000000a, 0x00000002, 0x00050048, 0x0000000a,
   0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000014, 0x0000000b,
   0x000014c7, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
   0x00030027, 0x00000006, 0x000014e5, 0x0003001e, 0x00000007, 0x00000006,
   0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0003001d, 0x00000009,
   0x00000008, 0x0003001e, 0x0000000a, 0x00000009, 0x00040020, 0x00000006,
   0x000014e5, 0x0000000a, 0x00040020, 0x0000000b, 0x00000009, 0x00000007,
   0x0004003b, 0x0000000b, 0x0000000c, 0x00000009, 0x00040015, 0x0000000d,
   0x00000020, 0x00000001, 0x0004002b, 0x0000000d, 0x0000000e, 0x00000000,
   0x00040020, 0x0000000f, 0x00000009, 0x00000006, 0x00040017, 0x00000012,
   0x00000008, 0x00000003, 0x00040020, 0x00000013, 0x00000001, 0x00000012,
   0x0004003b, 0x00000013, 0x00000014, 0x00000001, 0x0004002b, 0x00000008,
   0x00000015, 0x00000000, 0x00040020, 0x00000016, 0x00000001, 0x00000008,
   0x0004002b, 0x00000008, 0x00000019, 0x00000001, 0x00040020, 0x0000001a,
   0x000014e5, 0x00000008, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
   0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000f, 0x00000010,
   0x0000000c, 0x0000000e, 0x0004003d, 0x00000006, 0x00000011, 0x00000010,
   0x00050041, 0x00000016, 0x00000017, 0x00000014, 0x00000015, 0x0004003d,
   0x00000008, 0x00000018, 0x00000017, 0x00060041, 0x0000001a, 0x0000001b,
   0x00000011, 0x0000000e, 0x00000018, 0x0005003e, 0x0000001b, 0x00000019,
   0x00000002, 0x00000004, 0x000100fd, 0x00010038,
};

#define RAYGENS 3

enum form { DIRECT, INDIRECT, INDIRECT2 };
static const char *const form_names[] = {"direct", "indirect", "indirect 2"};

/* What a walk of one compute stream found. */
struct walk {
   unsigned launches, indirect_launches, group_launches, calls;
};

/* The memory of the streams of a command buffer. */
struct chunk {
   uint64_t addr;
   const uint32_t *map;
   size_t size;
};

static const uint32_t *
find(const struct chunk *chunks, unsigned count, uint64_t addr)
{
   for (unsigned i = 0; i < count; ++i) {
      if (addr >= chunks[i].addr && addr - chunks[i].addr < chunks[i].size)
         return chunks[i].map + (addr - chunks[i].addr) / 4;
   }
   return NULL;
}

/* Reads a stream as drm/asahi does on M3 and M4 (g15/gate.rs, g16/gate.rs) up
 * to its terminator. Other than there, a link with return is only counted. */
static void
walk_stream(const struct chunk *chunks, unsigned count, uint64_t addr,
            struct walk *walk)
{
   const uint32_t *w = find(chunks, count, addr);
   CHECK(w);
   for (unsigned records = 0; records < 8192; ++records) {
      switch (w[0]) {
      case 0x60000160:
      case 0x60001560:
      case 0x600215fe:
      case 0x600201fe:
         w++;
         continue;
      case 0x40000000:
         return;
      }

      if ((w[0] & 0xffff0000) == 0x20000000) {
         w = find(chunks, count, ((uint64_t)(w[0] & 0xffff) << 32) | w[1]);
         CHECK(w);
         continue;
      }
      if ((w[0] & 0xffff0000) == 0x30000000) {
         walk->calls++;
         w += 2;
         continue;
      }

      static const unsigned mode_words[] = {10, 9, 6};
      const unsigned mode = (w[0] >> 27) & 3;
      if ((w[0] >> 29) != 0 || mode >= ARRAY_SIZE(mode_words)) {
         fprintf(stderr, "FAIL record %08x %08x %08x %08x\n", w[0], w[1], w[2],
                 w[3]);
         exit(1);
      }
      walk->launches++;
      walk->indirect_launches += mode != 0;
      walk->group_launches += mode == AGX_CDM_MODE_INDIRECT_GLOBAL;
      w += mode_words[mode];
   }
   fprintf(stderr, "FAIL the stream does not end\n");
   exit(1);
}

static struct walk
walk_command_buffer(VkCommandBuffer cb)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   struct chunk chunks[16];
   unsigned count = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type != HK_CS_CDM)
         continue;
      CHECK(count + 2 <= ARRAY_SIZE(chunks));
      chunks[count++] = (struct chunk){cs->addr, cs->start, cs->root_size};
      if (cs->chunk.gpu != cs->addr) {
         chunks[count++] = (struct chunk){
            cs->chunk.gpu,
            cs->chunk.cpu,
            (const uint8_t *)cs->end - (const uint8_t *)cs->chunk.cpu,
         };
      }
   }

   struct walk walk = {0};
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM)
         walk_stream(chunks, count, cs->addr, &walk);
   }
   return walk;
}

int
main(int argc, char **argv)
{
   /* Keep what was printed if the driver crashes. */
   setvbuf(stdout, NULL, _IOLBF, 0);
   CHECK(argc == 2);
   const bool calls = !strcmp(argv[1], "calls");
   CHECK(calls || !strcmp(argv[1], "inline"));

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
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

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
   /* The shim is set up for ray tracing on every chip this runs on. */
   CHECK(rt_pipeline.rayTracingPipeline &&
         rt_pipeline.rayTracingPipelineTraceRaysIndirect &&
         rt_maintenance1.rayTracingPipelineTraceRaysIndirect2);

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
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &rt_pipeline,
      .bufferDeviceAddress = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f12,
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   static const char *const extensions[] = {
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
      VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   VkQueue queue;
   PROC(GetDeviceQueue)(device, 0, 0, &queue);
   printf("%s\n", agx_chip_name(hk_device_from_handle(device)->dev.chip));

   /* One buffer has the shader binding table, the indirect arguments and what
    * the shader writes. Nothing runs, so its contents do not matter. */
   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR,
   };
   VkBuffer buffer;
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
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
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &memory) == VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(device, buffer, memory, 0) == VK_SUCCESS);
   const VkBufferDeviceAddressInfo address_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buffer,
   };
   const VkDeviceAddress address =
      PROC(GetBufferDeviceAddress)(device, &address_info);

   const VkPushConstantRange push = {VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0,
                                     sizeof(address)};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   VkPipelineLayout layout;
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);

   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(raygen_code),
      .pCode = raygen_code,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &module_info, NULL, &module) ==
         VK_SUCCESS);
   VkPipelineShaderStageCreateInfo stages[RAYGENS];
   VkRayTracingShaderGroupCreateInfoKHR groups[RAYGENS];
   for (unsigned i = 0; i < RAYGENS; ++i) {
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR,
         .module = module,
         .pName = "main",
      };
      groups[i] = (VkRayTracingShaderGroupCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
         .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
         .generalShader = i,
         .closestHitShader = VK_SHADER_UNUSED_KHR,
         .anyHitShader = VK_SHADER_UNUSED_KHR,
         .intersectionShader = VK_SHADER_UNUSED_KHR,
      };
   }
   const VkRayTracingPipelineCreateInfoKHR pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = RAYGENS,
      .pStages = stages,
      .groupCount = RAYGENS,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = layout,
   };
   VkPipeline pipeline;
   CHECK(PROC(CreateRayTracingPipelinesKHR)(device, VK_NULL_HANDLE,
                                            VK_NULL_HANDLE, 1, &pipeline_info,
                                            NULL, &pipeline) == VK_SUCCESS);
   PROC(DestroyShaderModule)(device, module, NULL);
   VK_FROM_HANDLE(hk_ray_tracing_pipeline, rt, pipeline);
   CHECK(rt->kernel_count == RAYGENS);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   bool failed = false;
   for (enum form form = DIRECT; form <= INDIRECT2; ++form) {
      const VkCommandBufferAllocateInfo cai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      VkCommandBuffer cb;
      CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
      const VkCommandBufferBeginInfo bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
      PROC(CmdPushConstants)(cb, layout, VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0,
                             sizeof(address), &address);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                            pipeline);

      const VkStridedDeviceAddressRegionKHR raygen = {address + 1024, 64, 64};
      const VkStridedDeviceAddressRegionKHR none = {0};
      if (form == DIRECT) {
         PROC(CmdTraceRaysKHR)(cb, &raygen, &none, &none, &none, 64, 64, 1);
      } else if (form == INDIRECT) {
         PROC(CmdTraceRaysIndirectKHR)(cb, &raygen, &none, &none, &none,
                                       address);
      } else {
         PROC(CmdTraceRaysIndirect2KHR)(cb, address);
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      /* Called: the launch that selects, then the link. Inline: the launch that
       * writes the group counts, then one Mode-1 indirect launch per group on
       * chips with native indirect groups (or a grid helper + Mode-2 indirect
       * launch per group on legacy G15). */
      const struct agx_device *dev = &hk_device_from_handle(device)->dev;
      const bool native_groups =
         agx_dev_native_indirect_groups(dev) || agx_chip_hal300_path(dev->chip);
      const unsigned expected_groups = native_groups ? RAYGENS : 0;
      const unsigned min_inline_launches =
         native_groups ? 1 + RAYGENS : 1 + 2 * RAYGENS;
      const struct walk walk = walk_command_buffer(cb);
      VK_FROM_HANDLE(hk_cmd_buffer, hcb, cb);
      bool saw_bda_write = false;
      list_for_each_entry(struct hk_cs, cs, &hcb->control_streams, node) {
         if (cs->type != HK_CS_CDM)
            continue;
         CHECK(cs->uses_bda);
         if (cs->writes_bda)
            saw_bda_write = true;
      }
      CHECK(saw_bda_write);
      const bool ok = calls ? walk.calls == 1 && walk.indirect_launches == 0 &&
                                 walk.launches >= 1
                            : walk.calls == 0 &&
                                 walk.indirect_launches == RAYGENS &&
                                 walk.group_launches == expected_groups &&
                                 walk.launches >= min_inline_launches;
      printf("%s %-10s %u launches (%u indirect, %u mode 1), "
             "%u links with return\n",
             ok ? "ok  " : "FAIL", form_names[form], walk.launches,
             walk.indirect_launches, walk.group_launches, walk.calls);
      failed |= !ok;

      const VkSubmitInfo submit = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cb,
      };
      const VkResult submitted =
         PROC(QueueSubmit)(queue, 1, &submit, VK_NULL_HANDLE);
      const VkResult idle = PROC(DeviceWaitIdle)(device);
      if (submitted != VK_SUCCESS || idle != VK_SUCCESS) {
         printf("FAIL %-10s submit %d, wait %d\n", form_names[form], submitted,
                idle);
         return 1;
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyPipeline)(device, pipeline, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, memory, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
