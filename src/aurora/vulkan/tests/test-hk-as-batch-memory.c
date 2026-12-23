/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Which acceleration structure builds share a batch across a barrier, by the
 * memory they use (run under the no-op DRM shim, one run per chip).
 *
 * The driver keeps the batch open across a barrier between two builds and
 * lets the second one join if their addresses do not overlap. That says
 * nothing about memory that has two addresses: two sparse buffers bound to
 * the same bytes, a buffer with a capture/replay address, or memory that is
 * imported or can be exported. A build that uses any of it must not join
 * across the barrier, whatever else the device has allocated, and all other
 * builds must. hk_m5_as_batch covers the rule itself with made-up addresses;
 * this covers which buffers and memory it applies to.
 */
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"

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

static struct hk_device *dev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

enum kind {
   ORDINARY,
   SPARSE,
   SPARSE_ALIASED,
   SPARSE_RESIDENCY_ALIASED,
   CAPTURE_REPLAY,
   EXPORTABLE,
   IMPORTED_FD,
   IMPORTED_HOST,
   KIND_COUNT,
};

static const char *kind_names[KIND_COUNT] = {
   [ORDINARY] = "ordinary",
   [SPARSE] = "sparse",
   [SPARSE_ALIASED] = "sparse aliased",
   [SPARSE_RESIDENCY_ALIASED] = "sparse resident aliased",
   [CAPTURE_REPLAY] = "capture/replay",
   [EXPORTABLE] = "exportable",
   [IMPORTED_FD] = "imported fd",
   [IMPORTED_HOST] = "imported host pointer",
};

enum { BUFFER_SIZE = 1 << 20 };

/* The shim cannot import: another BO stands in for the one behind the fd. */
__typeof__(agx_bo_import) __wrap_agx_bo_import;
struct agx_bo *
__wrap_agx_bo_import(struct agx_device *agx, int fd)
{
   struct agx_bo *bo =
      agx_bo_create(agx, BUFFER_SIZE, 0, AGX_BO_SHAREABLE, "Imported");
   if (bo)
      bo->flags |= AGX_BO_SHARED;
   return bo;
}

struct memory_buffer {
   VkBuffer buffer;
   VkDeviceMemory memory, exported;
   void *host;
   VkDeviceAddress address;
};

static struct memory_buffer
create(enum kind kind)
{
   struct memory_buffer b = {0};
   VkBufferCreateFlags create_flags = 0;
   if (kind == SPARSE)
      create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
   else if (kind == SPARSE_ALIASED)
      create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                     VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
   else if (kind == SPARSE_RESIDENCY_ALIASED)
      create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                     VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                     VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
   else if (kind == CAPTURE_REPLAY)
      create_flags = VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;

   const VkExternalMemoryHandleTypeFlagBits fd_type =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
   const VkExternalMemoryHandleTypeFlagBits host_type =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
   const VkExternalMemoryBufferCreateInfo external = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
      .handleTypes = kind == IMPORTED_HOST ? host_type : fd_type,
   };
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = kind >= EXPORTABLE ? &external : NULL,
      .flags = create_flags,
      .size = BUFFER_SIZE,
      .usage =
         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
   };
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &b.buffer) == VK_SUCCESS);

   /* A sparse buffer has its address from the start, and can be bound after
    * the command buffer that names it was recorded. */
   if (!(create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)) {
      VkMemoryRequirements req;
      PROC(GetBufferMemoryRequirements)(device, b.buffer, &req);
      const VkMemoryAllocateFlagsInfo flags = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
                  (kind == CAPTURE_REPLAY
                      ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT
                      : 0),
      };
      const VkExportMemoryAllocateInfo export_info = {
         .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
         .pNext = &flags,
         .handleTypes = fd_type,
      };
      VkMemoryAllocateInfo alloc = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = kind == EXPORTABLE || kind == IMPORTED_FD
                     ? (const void *)&export_info
                     : (const void *)&flags,
         .allocationSize = align64(req.size, 65536),
         .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
      };
      VkImportMemoryFdInfoKHR import_fd = {
         .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
         .pNext = &flags,
         .handleType = fd_type,
      };
      VkImportMemoryHostPointerInfoEXT import_host = {
         .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
         .pNext = &flags,
         .handleType = host_type,
      };
      if (kind == IMPORTED_FD) {
         CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &b.exported) ==
               VK_SUCCESS);
         const VkMemoryGetFdInfoKHR get_fd = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            .memory = b.exported,
            .handleType = fd_type,
         };
         CHECK(PROC(GetMemoryFdKHR)(device, &get_fd, &import_fd.fd) ==
               VK_SUCCESS);
         alloc.pNext = &import_fd;
      } else if (kind == IMPORTED_HOST) {
         CHECK(!posix_memalign(&b.host, 65536, alloc.allocationSize));
         import_host.pHostPointer = b.host;
         VkMemoryHostPointerPropertiesEXT props = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
         };
         CHECK(PROC(GetMemoryHostPointerPropertiesEXT)(
                  device, host_type, b.host, &props) == VK_SUCCESS);
         alloc.memoryTypeIndex =
            ffs(req.memoryTypeBits & props.memoryTypeBits) - 1;
         alloc.pNext = &import_host;
      }
      CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &b.memory) ==
            VK_SUCCESS);
      CHECK(PROC(BindBufferMemory)(device, b.buffer, b.memory, 0) ==
            VK_SUCCESS);
   }

   const VkBufferDeviceAddressInfo address = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = b.buffer,
   };
   b.address = PROC(GetBufferDeviceAddress)(device, &address);
   CHECK(b.address);
   return b;
}

static void
destroy(struct memory_buffer *b)
{
   PROC(DestroyBuffer)(device, b->buffer, NULL);
   PROC(FreeMemory)(device, b->memory, NULL);
   PROC(FreeMemory)(device, b->exported, NULL);
   free(b->host);
}

enum { STORAGE, SCRATCH, VERTICES, USE_COUNT };
static const char *use_names[USE_COUNT] = {"structure", "scratch", "vertices"};

/* Record two builds with a barrier between them, and return whether the second
 * one joined the batch of the first. use is the memory of build which that is
 * special, the rest is ordinary; if both, one buffer of its kind for each. */
static bool
joins(VkCommandPool pool, struct memory_buffer (*ordinary)[USE_COUNT],
      const struct memory_buffer *special, unsigned use, unsigned which)
{
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

   VkAccelerationStructureKHR as[2];
   for (unsigned i = 0; i < 2; ++i) {
      const struct memory_buffer *mem[USE_COUNT];
      for (unsigned u = 0; u < USE_COUNT; ++u) {
         mem[u] = special && u == use && (which & (1u << i)) ? &special[i]
                                                             : &ordinary[i][u];
      }
      const VkAccelerationStructureCreateInfoKHR as_info = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
         .buffer = mem[STORAGE]->buffer,
         .size = 65536,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      };
      CHECK(PROC(CreateAccelerationStructureKHR)(device, &as_info, NULL,
                                                 &as[i]) == VK_SUCCESS);
      const VkAccelerationStructureGeometryKHR geometry = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = mem[VERTICES]->address,
            .vertexStride = 12,
            .maxVertex = 47,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
         },
      };
      const VkAccelerationStructureBuildGeometryInfoKHR build = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
         .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
         .dstAccelerationStructure = as[i],
         .geometryCount = 1,
         .pGeometries = &geometry,
         .scratchData.deviceAddress = mem[SCRATCH]->address,
      };
      const VkAccelerationStructureBuildRangeInfoKHR range = {
         .primitiveCount = 16,
      };
      const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range;
      if (i) {
         const VkMemoryBarrier2 barrier = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask =
               VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                             VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            .dstStageMask =
               VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                             VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &barrier,
         };
         PROC(CmdPipelineBarrier2)(cb, &dep);
      }
      PROC(CmdBuildAccelerationStructuresKHR)(cb, 1, &build, &ranges);
   }

   const unsigned pending =
      util_dynarray_num_elements(&cmd->as_build_pending.infos,
                                 VkAccelerationStructureBuildGeometryInfoKHR);
   CHECK(pending == 1 || pending == 2);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   for (unsigned i = 0; i < 2; ++i)
      PROC(DestroyAccelerationStructureKHR)(device, as[i], NULL);
   return pending == 2;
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
   bool host_import = false;
   for (uint32_t i = 0; i < ext_count; ++i) {
      host_import |= !strcmp(exts[i].extensionName,
                             VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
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
   VkPhysicalDeviceSynchronization2Features sync2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
      .pNext = &as_features,
      .synchronization2 = VK_TRUE,
   };
   VkPhysicalDeviceBufferDeviceAddressFeaturesEXT bda = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT,
      .pNext = &sync2,
      .bufferDeviceAddress = VK_TRUE,
      .bufferDeviceAddressCaptureReplay = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .sparseBinding = VK_TRUE,
      .sparseResidencyBuffer = VK_TRUE,
      .sparseResidencyAliased = VK_TRUE,
   };
   const char *extensions[] = {
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
      VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
      VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &bda,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = host_import ? 5 : 4,
      .ppEnabledExtensionNames = extensions,
      .pEnabledFeatures = &features,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   CHECK(dev->m5_native_as || dev->g17p_native_as);
   printf("%s, host import: %s\n", agx_chip_name(dev->dev.chip),
          host_import ? "yes" : "no");

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) == VK_SUCCESS);

   struct memory_buffer ordinary[2][USE_COUNT];
   for (unsigned i = 0; i < 2 * USE_COUNT; ++i)
      ordinary[i / USE_COUNT][i % USE_COUNT] = create(ORDINARY);
   const uint32_t ranges = p_atomic_read(&dev->alias_ranges.count);
   CHECK(joins(pool, ordinary, NULL, 0, 0));

   bool failed = false;
   for (enum kind kind = ORDINARY; kind < KIND_COUNT; ++kind) {
      if (kind == IMPORTED_HOST && !host_import)
         continue;
      struct memory_buffer special[2] = {create(kind), create(kind)};
      VK_FROM_HANDLE(hk_buffer, buffer, special[0].buffer);
      CHECK((buffer->va != NULL) == (kind >= SPARSE && kind <= CAPTURE_REPLAY));

      for (unsigned use = 0; use < USE_COUNT; ++use) {
         /* In the first build, in the second one, in both. */
         for (unsigned which = 1; which < 4; ++which) {
            if (joins(pool, ordinary, special, use, which) !=
                (kind == ORDINARY)) {
               fprintf(stderr, "FAIL %s %s of build%s: %s\n", kind_names[kind],
                       use_names[use],
                       which == 1   ? " 1"
                       : which == 2 ? " 2"
                                    : "s 1 and 2",
                       kind == ORDINARY ? "split" : "joined across the barrier");
               failed = true;
            }
         }
      }
      /* It is a property of the memory, not of the device. */
      if (!joins(pool, ordinary, NULL, 0, 0)) {
         fprintf(stderr, "FAIL ordinary builds split while %s memory exists\n",
                 kind_names[kind]);
         failed = true;
      }
      for (unsigned i = 0; i < 2; ++i)
         destroy(&special[i]);
      CHECK(p_atomic_read(&dev->alias_ranges.count) == ranges);
      printf("checked %s\n", kind_names[kind]);
   }

   /* One scratch buffer for both builds, at one address. */
   const struct memory_buffer shared[2] = {ordinary[0][SCRATCH],
                                           ordinary[0][SCRATCH]};
   CHECK(!joins(pool, ordinary, shared, SCRATCH, 3));

   for (unsigned i = 0; i < 2 * USE_COUNT; ++i)
      destroy(&ordinary[i / USE_COUNT][i % USE_COUNT]);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
