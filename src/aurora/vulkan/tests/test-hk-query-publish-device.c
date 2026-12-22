/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The flush before a store that tells the host to read earlier results (run
 * under the no-op DRM shim, one run per chip).
 *
 * vkGetQueryPoolResults() and vkGetEventStatus() may look at a query's
 * availability or an event while the submission is still running. The
 * results are then only visible if the flush recorded right before that
 * store has memory scope, on the chips whose strong flush has such a form.
 * Record every kind of query and an event through the API, and look at the
 * record that ends the stream at the moment the store is recorded.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_event.h"
#include "hk_query_pool.h"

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
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

/* The addresses whose stores the current case watches. */
static uint64_t watch_lo, watch_hi;
static unsigned stores, unpublished;
static const char *case_name;

/* The last parameters uploaded, which name the targets of a batch of stores
 * (hk_dispatch_imm_writes()). */
static struct {
   uint64_t gpu;
   uint32_t size;
   uint8_t data[4096];
} upload;

static bool
watched(uint64_t address)
{
   return address >= watch_lo && address < watch_hi;
}

static bool
memory_scope_form(void)
{
   return hk_cdm_memory_scope_form(dev);
}

/* A watched store is about to be recorded in cs. */
static void
check_store(const struct hk_cs *cs)
{
   stores++;
   CHECK(cs && cs->type == HK_CS_CDM);

   uint8_t want[AGX3_CDM_BARRIER_SIZE], plain[AGX3_CDM_BARRIER_SIZE];
   uint32_t have;
   memcpy(&have, (const uint8_t *)cs->current - sizeof(have), sizeof(have));
   if (agx_chip_is_agx2(dev->dev.chip)) {
      CHECK(cs->current == cs->strong_flush_end);
      return;
   }

   CHECK(hk_cdm_pack_visibility_flush(dev, true, want));
   CHECK(hk_cdm_pack_visibility_flush(dev, false, plain));
   CHECK(memory_scope_form() == !!memcmp(want, plain, sizeof(want)));
   uint32_t want_word;
   static_assert(sizeof(want_word) == sizeof(want), "one word");
   memcpy(&want_word, want, sizeof(want));
   const bool ok = cs->current == cs->strong_flush_end && have == want_word &&
                   (!memory_scope_form() || cs->current == cs->memory_flush_end);
   if (!ok) {
      unpublished++;
      fprintf(stderr, "  %s: the store follows 0x%08x, expected 0x%08x\n",
              case_name, have, want_word);
   }
}

void __real_hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd,
                                   struct hk_cs **target, uint64_t address,
                                   uint64_t size, uint32_t value);
void __wrap_hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd,
                                   struct hk_cs **target, uint64_t address,
                                   uint64_t size, uint32_t value);
void
__wrap_hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                              uint64_t address, uint64_t size, uint32_t value)
{
   if (watched(address))
      check_store(*target);
   __real_hk_g17p_meta_fill_addr(cmd, target, address, size, value);
}

uint64_t __real_hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                               uint32_t size, uint32_t alignment);
uint64_t __wrap_hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                               uint32_t size, uint32_t alignment);
uint64_t
__wrap_hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                      uint32_t size, uint32_t alignment)
{
   upload.gpu = __real_hk_pool_upload(cmd, data, size, alignment);
   upload.size = MIN2(size, sizeof(upload.data));
   memcpy(upload.data, data, upload.size);
   return upload.gpu;
}

void __real_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   const struct hk_cs *cs = barrier & AGX_POSTGFX  ? cmd->current_cs.post_gfx
                            : barrier & AGX_PREGFX ? cmd->current_cs.pre_gfx
                                                   : cmd->current_cs.cs;
   uint64_t address;
   if (idx == LIBAGX_WRITE_U32) {
      memcpy(&address, data, sizeof(address));
      if (watched(address))
         check_store(cs);
   } else if (idx == LIBAGX_WRITE_U32S || idx == LIBAGX_WRITE_U32S_ORDERED) {
      memcpy(&address, data, sizeof(address));
      CHECK(address == upload.gpu);
      const struct libagx_imm_write *w = (const void *)upload.data;
      for (unsigned i = 0; i < upload.size / sizeof(*w); ++i) {
         if (watched(w[i].address)) {
            check_store(cs);
            break;
         }
      }
   }
   __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
}

static VkCommandPool pool;
static VkBuffer buffer;
static bool failed;

static VkCommandBuffer
begin(const char *name)
{
   case_name = name;
   stores = unpublished = 0;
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
   return cb;
}

static void
end(VkCommandBuffer cb, unsigned expected)
{
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   const bool ok = stores == expected && !unpublished;
   printf("%s %-24s %u stores, %u not visible to the host\n",
          ok ? "ok  " : "FAIL", case_name, stores, unpublished);
   failed |= !ok;
   watch_lo = watch_hi = 0;
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

static VkQueryPool
query_pool(VkQueryType type, VkQueryPipelineStatisticFlags stats)
{
   const VkQueryPoolCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = type,
      .queryCount = 4,
      .pipelineStatistics = stats,
   };
   VkQueryPool q;
   CHECK(PROC(CreateQueryPool)(device, &info, NULL, &q) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_query_pool, hq, q);
   CHECK(!hq->oq_queries);
   watch_lo = hq->bo->va->addr;
   watch_hi = watch_lo + hq->query_start;
   CHECK(watch_hi > watch_lo);
   return q;
}

static void
work(VkCommandBuffer cb)
{
   PROC(CmdFillBuffer)(cb, buffer, 0, 4096, 1);
}

static void
begin_rendering(VkCommandBuffer cb, uint32_t view_mask)
{
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {64, 64},
      .layerCount = 1,
      .viewMask = view_mask,
   };
   PROC(CmdBeginRendering)(cb, &info);
}

/* Compute invocations: the store is in the same stream as the work. */
static void
check_compute_statistics(void)
{
   VkCommandBuffer cb = begin("compute statistics");
   VkQueryPool q =
      query_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS,
                 VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT);
   PROC(CmdBeginQuery)(cb, q, 0, 0);
   work(cb);
   PROC(CmdEndQuery)(cb, q, 0);
   end(cb, 1);
   PROC(DestroyQueryPool)(device, q, NULL);
}

/* Fragment invocations: the store follows the render in a stream of its own. */
static void
check_graphics_statistics(void)
{
   VkCommandBuffer cb = begin("fragment statistics");
   VkQueryPool q =
      query_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS,
                 VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
   PROC(CmdBeginQuery)(cb, q, 0, 0);
   begin_rendering(cb, 0);
   PROC(CmdEndRendering)(cb);
   PROC(CmdEndQuery)(cb, q, 0);
   end(cb, 1);
   PROC(DestroyQueryPool)(device, q, NULL);
}

/* The queries of the other views are zeroed, then marked available. Only
 * native AGX3 marks them in a store of its own. */
static void
check_multiview_statistics(void)
{
   VkCommandBuffer cb = begin("multiview statistics");
   VkQueryPool q =
      query_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS,
                 VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
   VK_FROM_HANDLE(hk_query_pool, hq, q);
   begin_rendering(cb, 0x3);
   PROC(CmdBeginQuery)(cb, q, 0, 0);
   PROC(CmdEndQuery)(cb, q, 0);
   PROC(CmdEndRendering)(cb);
   end(cb, hk_query_reset_publish_meta_fill(dev->dev.chip, hq->avail_shift) ? 2
                                                                            : 1);
   PROC(DestroyQueryPool)(device, q, NULL);
}

/* Transform feedback outside a render: in the compute stream, or after the
 * graphics work. */
static void
check_transform_feedback(void)
{
   VkCommandBuffer cb = begin("transform feedback");
   VkQueryPool q = query_pool(VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT, 0);
   PROC(CmdBeginQueryIndexedEXT)(cb, q, 0, 0, 0);
   begin_rendering(cb, 0);
   PROC(CmdEndRendering)(cb);
   work(cb);
   PROC(CmdEndQueryIndexedEXT)(cb, q, 0, 0);
   end(cb, 1);
   PROC(DestroyQueryPool)(device, q, NULL);
}

/* Transform feedback that ends inside its render on HAL300: in the stream of
 * the geometry helpers, before the render. */
static void
check_transform_feedback_pre_gfx(void)
{
   if (!agx_chip_hal300_path(dev->dev.chip))
      return;

   VkCommandBuffer cb = begin("transform feedback, pre");
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   VkQueryPool q = query_pool(VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT, 0);
   begin_rendering(cb, 0);
   PROC(CmdBeginQueryIndexedEXT)(cb, q, 0, 0, 0);
   /* The streams a draw with a geometry helper would open. */
   CHECK(hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.gfx, false));
   CHECK(hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true));
   PROC(CmdEndQueryIndexedEXT)(cb, q, 0, 0);
   CHECK(stores == 1);
   PROC(CmdEndRendering)(cb);
   end(cb, 1);
   PROC(DestroyQueryPool)(device, q, NULL);
}

/* The size of an acceleration structure. Consecutive queries share a store on
 * native AGX3. */
static void
check_acceleration_structure_size(void)
{
   const VkAccelerationStructureCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = buffer,
      .size = 65536,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
   };
   VkAccelerationStructureKHR as;
   CHECK(PROC(CreateAccelerationStructureKHR)(device, &info, NULL, &as) ==
         VK_SUCCESS);
   VkCommandBuffer cb = begin("structure size");
   VkQueryPool q =
      query_pool(VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, 0);
   PROC(CmdWriteAccelerationStructuresPropertiesKHR)
   (cb, 1, &as, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, q, 0);
   end(cb, 1);
   PROC(DestroyQueryPool)(device, q, NULL);
   PROC(DestroyAccelerationStructureKHR)(device, as, NULL);
}

/* An event set after its data was made available to the host. */
static void
check_event(void)
{
   const VkEventCreateInfo info = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
   VkEvent event;
   CHECK(PROC(CreateEvent)(device, &info, NULL, &event) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_event, ev, event);
   VkCommandBuffer cb = begin("event");
   watch_lo = ev->addr;
   watch_hi = watch_lo + 4;
   work(cb);
   const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
   };
   PROC(CmdSetEvent2)(cb, event, &dep);
   end(cb, 1);
   PROC(DestroyEvent)(device, event, NULL);
}

/* Work the host cannot see the end of keeps the flush it had: resetting
 * queries and copying their results is ordered among GPU work only. */
static void
check_gpu_only(void)
{
   if (!memory_scope_form() || agx_chip_g17_m5(dev->dev.chip) ||
       agx_chip_indirect_geometry_flush(dev->dev.chip))
      return;

   VkCommandBuffer cb = begin("reset and copy");
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   VkQueryPool q =
      query_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS,
                 VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT);
   PROC(CmdResetQueryPool)(cb, q, 0, 4);
   PROC(CmdCopyQueryPoolResults)
   (cb, q, 0, 4, buffer, 0, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   CHECK(cmd->current_cs.cs && !cmd->current_cs.cs->memory_flush_end);
   end(cb, 0);
   PROC(DestroyQueryPool)(device, q, NULL);
}

int
main(void)
{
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

   uint32_t ext_count = 0;
   CHECK(IPROC(EnumerateDeviceExtensionProperties)(pdev, NULL, &ext_count,
                                                   NULL) == VK_SUCCESS);
   VkExtensionProperties *exts = calloc(ext_count, sizeof(*exts));
   CHECK(exts && IPROC(EnumerateDeviceExtensionProperties)(
                    pdev, NULL, &ext_count, exts) == VK_SUCCESS);
   bool has_as = false;
   for (uint32_t i = 0; i < ext_count; ++i) {
      has_as |= !strcmp(exts[i].extensionName,
                        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
   }
   free(exts);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR as_features = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
      .pNext = has_as ? &as_features : NULL,
      .transformFeedback = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &xfb,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &f12,
      .multiview = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .pipelineStatisticsQuery = VK_TRUE,
   };
   const char *extensions[] = {
      VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f11,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = has_as ? 3 : 1,
      .ppEnabledExtensionNames = extensions,
      .pEnabledFeatures = &features,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) == VK_SUCCESS);
   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               (has_as
                   ? VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                   : 0),
   };
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &memory) == VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(device, buffer, memory, 0) == VK_SUCCESS);

   printf("%s, memory scope form: %s\n", agx_chip_name(dev->dev.chip),
          memory_scope_form() ? "yes" : "no");
   check_compute_statistics();
   check_graphics_statistics();
   check_multiview_statistics();
   check_transform_feedback();
   check_transform_feedback_pre_gfx();
   if (has_as)
      check_acceleration_structure_size();
   check_event();
   check_gpu_only();

   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
