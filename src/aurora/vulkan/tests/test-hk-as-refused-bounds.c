/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Node encoding and the envelope run without a barrier between them, so each
 * decides on its own whether a structure's bounds fit the nodes. Run both, for
 * every path that finishes a native structure, on a Vulkan CPU device: a header
 * is live only over nodes that were written, and bounds that do not fit still
 * leave a header, one that nothing enters and that an update can bring back.
 *
 * The launch geometries that a large Gen1 update prepares for itself are checked
 * here too: the command processor consumes them unseen, stale ones as well.
 *
 * Every row is checked before the test fails, so its output lists all of the
 * rows that a change breaks.
 */

#undef NDEBUG
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bvh/hk_build_interface.h"
#include "hk_agx3_as_layout.h"
#include "libagx/agx3c_as_metadata.h"
#include "libagx/gen1_as_metadata.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vulkan/runtime/bvh/vk_bvh_defines.h"

#define VK_OK(expr) do { \
   VkResult status = (expr); \
   if (status != VK_SUCCESS) { \
      fprintf(stderr, "%s failed (%d)\n", #expr, status); \
      abort(); \
   } \
} while (0)

static const uint32_t m5_node_spv[] = {
#include "bvh/hk_agx3c_legacy_leaf.spv.h"
};
static const uint32_t m5_envelope_spv[] = {
#include "bvh/hk_agx3c_legacy_envelope.spv.h"
};
static const uint32_t m5_refit_spv[] = {
#include "bvh/hk_agx3c_legacy_direct_refit_f32.spv.h"
};
static const uint32_t gen1_node_spv[] = {
#include "bvh/hk_agx3_gen1_leaf.spv.h"
};
static const uint32_t gen1_instances_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_instances.spv.h"
};
static const uint32_t gen1_envelope_spv[] = {
#include "bvh/hk_agx3_gen1_envelope.spv.h"
};
static const uint32_t gen1_refit_spv[] = {
#include "bvh/hk_agx3_refit.spv.h"
};
static const uint32_t gen1_refit_encode_spv[] = {
#include "bvh/hk_agx3_refit_encode.spv.h"
};
static const uint32_t gen1_refit_inner_spv[] = {
#include "bvh/hk_agx3_refit_inner.spv.h"
};
static const uint32_t gen1_refit_top_spv[] = {
#include "bvh/hk_agx3_refit_top.spv.h"
};

enum pipe {
   M5_NODE, M5_ENVELOPE, M5_REFIT,
   GEN1_NODE, GEN1_INSTANCES, GEN1_ENVELOPE, GEN1_REFIT, GEN1_REFIT_ENCODE,
   GEN1_REFIT_INNER, GEN1_REFIT_TOP,
   PIPE_COUNT,
};

static const struct {
   const uint32_t *code;
   size_t size;
   bool subgroups; /* encodes a node's children in eight lanes */
} shaders[PIPE_COUNT] = {
   [M5_NODE] = {m5_node_spv, sizeof(m5_node_spv), true},
   [M5_ENVELOPE] = {m5_envelope_spv, sizeof(m5_envelope_spv), false},
   [M5_REFIT] = {m5_refit_spv, sizeof(m5_refit_spv), true},
   [GEN1_NODE] = {gen1_node_spv, sizeof(gen1_node_spv), true},
   [GEN1_INSTANCES] = {gen1_instances_spv, sizeof(gen1_instances_spv), true},
   [GEN1_ENVELOPE] = {gen1_envelope_spv, sizeof(gen1_envelope_spv), false},
   [GEN1_REFIT] = {gen1_refit_spv, sizeof(gen1_refit_spv), true},
   [GEN1_REFIT_ENCODE] = {gen1_refit_encode_spv, sizeof(gen1_refit_encode_spv), true},
   [GEN1_REFIT_INNER] = {gen1_refit_inner_spv, sizeof(gen1_refit_inner_spv), true},
   [GEN1_REFIT_TOP] = {gen1_refit_top_spv, sizeof(gen1_refit_top_spv), true},
};

enum { ARENA_BYTES = 1024 * 1024, IMAGE_BYTES = 4096, ID = 7 };
/* The largest of the push constants, like the driver's. */
#define PUSH_BYTES sizeof(struct hk_agx3_refit_args)

struct context {
   VkInstance instance;
   VkPhysicalDevice physical;
   VkDevice device;
   VkQueue queue;
   VkCommandPool pool;
   VkCommandBuffer cmd;
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkPipelineLayout layout;
   VkPipeline pipes[PIPE_COUNT];
   bool can_encode;
   uint8_t *map;
   uint64_t address;
   size_t used;
};

static unsigned failures;
static char scope[256];

static void PRINTFLIKE(2, 3)
check(bool ok, const char *format, ...)
{
   if (ok)
      return;
   ++failures;
   va_list args;
   va_start(args, format);
   fprintf(stderr, "FAIL %s: ", scope);
   vfprintf(stderr, format, args);
   fputc('\n', stderr);
   va_end(args);
}

static VkPipeline
create_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes)
{
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes, .pCode = spv,
   };
   VkShaderModule module;
   VK_OK(vkCreateShaderModule(ctx->device, &module_info, NULL, &module));
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main",
      },
      .layout = ctx->layout,
   };
   VkPipeline result;
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info,
                                  NULL, &result));
   vkDestroyShaderModule(ctx->device, module, NULL);
   return result;
}

static bool
select_device(struct context *ctx, uint32_t *family)
{
   uint32_t count = 0;
   VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, NULL));
   VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
   assert(devices || !count);
   if (count)
      VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, devices));

   const VkSubgroupFeatureFlags required =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
      VK_SUBGROUP_FEATURE_CLUSTERED_BIT;

   for (uint32_t i = 0; i < count && !ctx->physical; ++i) {
      VkPhysicalDeviceSubgroupProperties subgroup = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup,
      };
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      };
      VkPhysicalDeviceVulkan11Features f11 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12,
      };
      VkPhysicalDeviceFeatures2 features = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11,
      };
      vkGetPhysicalDeviceProperties2(devices[i], &props);
      if (props.properties.apiVersion < VK_API_VERSION_1_2)
         continue;
      vkGetPhysicalDeviceFeatures2(devices[i], &features);
      if (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU ||
          props.properties.limits.maxPushConstantsSize < PUSH_BYTES ||
          !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
          (subgroup.supportedOperations & required) != required ||
          !features.features.shaderInt16 || !features.features.shaderInt64 ||
          !f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess ||
          !f12.shaderFloat16 || !f12.shaderInt8 || !f12.bufferDeviceAddress ||
          !f12.scalarBlockLayout || !f12.vulkanMemoryModel ||
          !f12.vulkanMemoryModelAvailabilityVisibilityChains)
         continue;

      uint32_t queue_count = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, NULL);
      VkQueueFamilyProperties *queues = calloc(queue_count, sizeof(*queues));
      assert(queues || !queue_count);
      if (queue_count)
         vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, queues);
      for (uint32_t q = 0; q < queue_count; ++q) {
         if (queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            *family = q;
            ctx->physical = devices[i];
            /* Node encoding needs whole nodes of eight lanes in a subgroup. */
            ctx->can_encode = subgroup.subgroupSize >= 8 && subgroup.subgroupSize <= 32;
            printf("Executing on %s, %u lanes%s\n", props.properties.deviceName,
                   subgroup.subgroupSize, ctx->can_encode ? "" : ": envelopes only");
            break;
         }
      }
      free(queues);
   }

   free(devices);
   return ctx->physical != VK_NULL_HANDLE;
}

static bool
init(struct context *ctx)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo instance = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&instance, NULL, &ctx->instance) != VK_SUCCESS)
      return false;

   uint32_t family = 0;
   if (!select_device(ctx, &family)) {
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .storageBuffer8BitAccess = VK_TRUE, .shaderFloat16 = VK_TRUE,
      .shaderInt8 = VK_TRUE, .bufferDeviceAddress = VK_TRUE,
      .scalarBlockLayout = VK_TRUE, .vulkanMemoryModel = VK_TRUE,
      .vulkanMemoryModelAvailabilityVisibilityChains = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = (void *)&f12, .storageBuffer16BitAccess = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .shaderInt16 = VK_TRUE, .shaderInt64 = VK_TRUE,
   };
   const VkDeviceCreateInfo device = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f11,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue,
      .pEnabledFeatures = &features,
   };
   VK_OK(vkCreateDevice(ctx->physical, &device, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, family, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pool = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pool, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo cmd = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &cmd, &ctx->cmd));

   const VkBufferCreateInfo buffer = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = ARENA_BYTES,
      .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &buffer, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   VkPhysicalDeviceMemoryProperties memory;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &memory);
   const VkMemoryPropertyFlags coherent =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < memory.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << type)) ||
           (memory.memoryTypes[type].propertyFlags & coherent) != coherent))
      ++type;
   assert(type < memory.memoryTypeCount);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags,
      .allocationSize = req.size, .memoryTypeIndex = type,
   };
   VK_OK(vkAllocateMemory(ctx->device, &alloc, NULL, &ctx->memory));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->memory, 0));
   void *map;
   VK_OK(vkMapMemory(ctx->device, ctx->memory, 0, VK_WHOLE_SIZE, 0, &map));
   ctx->map = map;
   const VkBufferDeviceAddressInfo address = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &address);
   assert(ctx->address && !(ctx->address & 63));

   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = PUSH_BYTES,
   };
   const VkPipelineLayoutCreateInfo layout = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pc,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &layout, NULL, &ctx->layout));
   for (unsigned i = 0; i < PIPE_COUNT; ++i) {
      if (ctx->can_encode || !shaders[i].subgroups)
         ctx->pipes[i] = create_pipeline(ctx, shaders[i].code, shaders[i].size);
   }
   return true;
}

static void
finish(struct context *ctx)
{
   for (unsigned i = 0; i < PIPE_COUNT; ++i)
      vkDestroyPipeline(ctx->device, ctx->pipes[i], NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkUnmapMemory(ctx->device, ctx->memory);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

/* Zeroed memory at a multiple of the M5 image alignment. */
static void *
reserve(struct context *ctx, size_t bytes)
{
   const uint64_t base = ctx->address + ctx->used;
   ctx->used += ALIGN_POT(base, (uint64_t)LIBAGX_M5_AS_IMAGE_ALIGN) - base;
   assert(ctx->used + bytes <= ARENA_BYTES);
   void *ptr = ctx->map + ctx->used;
   ctx->used += bytes;
   memset(ptr, 0, bytes);
   return ptr;
}

static uint64_t
va(struct context *ctx, const void *ptr)
{
   return ctx->address + ((const uint8_t *)ptr - ctx->map);
}

static void
begin(struct context *ctx)
{
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkResetCommandPool(ctx->device, ctx->pool, 0));
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &info));
}

static void
barrier(struct context *ctx, VkPipelineStageFlags stage, VkAccessFlags access)
{
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = access,
   };
   vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, stage, 0,
                        1, &barrier, 0, NULL, 0, NULL);
}

static void
compute_barrier(struct context *ctx)
{
   barrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static void
submit(struct context *ctx)
{
   barrier(ctx, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &submit, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

static void
dispatch(struct context *ctx, enum pipe pipe, const void *push, size_t size,
         uint32_t groups)
{
   assert(size <= PUSH_BYTES && ctx->pipes[pipe]);
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipes[pipe]);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                      0, size, push);
   vkCmdDispatch(ctx->cmd, groups, 1, 1);
}

/* WIDE bounds have no encoding on some axis: measured from its rounded origin,
 * their extent is not a finite float. All others fit, even if their surface area
 * leaves the range of float32. */
enum fit { FITS, WIDE };

static const struct row {
   const char *name;
   struct vk_aabb box;
   enum fit fit;
} rows[] = {
   {"+-1 on every axis", {{-1, -1, -1}, {1, 1, 1}}, FITS},
   {"+-FLT_MAX on every axis",
    {{-FLT_MAX, -FLT_MAX, -FLT_MAX}, {FLT_MAX, FLT_MAX, FLT_MAX}}, WIDE},
   {"+-FLT_MAX/2 on every axis",
    {{-FLT_MAX / 2, -FLT_MAX / 2, -FLT_MAX / 2},
     {FLT_MAX / 2, FLT_MAX / 2, FLT_MAX / 2}}, WIDE},
   {"y -FLT_MAX..0, x and z +-0.1",
    {{-0.1f, -FLT_MAX, -0.1f}, {0.1f, 0, 0.1f}}, WIDE},
   {"y -FLT_MAX..0, x and z +-100",
    {{-100, -FLT_MAX, -100}, {100, 0, 100}}, WIDE},
   {"line along y, -FLT_MAX..0", {{0, -FLT_MAX, 0}, {0, 0, 0}}, WIDE},
   {"line along y, +-FLT_MAX", {{0, -FLT_MAX, 0}, {0, FLT_MAX, 0}}, WIDE},
   /* The longest lines that do fit: the lowest origin is -0x1.fep127. */
   {"line along y, 0..FLT_MAX", {{0, 0, 0}, {0, FLT_MAX, 0}}, FITS},
   {"line along y, -0x1.fep127..0", {{0, -0x1.fep127f, 0}, {0, 0, 0}}, FITS},
   {"y 0..infinity, x and z 0..1", {{0, 0, 0}, {1, INFINITY, 1}}, WIDE},
   {"+-1e20 on every axis",
    {{-1e20f, -1e20f, -1e20f}, {1e20f, 1e20f, 1e20f}}, FITS},
   {"+-1e-20 on every axis",
    {{-1e-20f, -1e-20f, -1e-20f}, {1e-20f, 1e-20f, 1e-20f}}, FITS},
   /* Planes, which the Gen1 envelope pads: to FLT_MAX at 0x1.fffdfep127, and
    * downwards from there on. */
   {"plane at x 0x1.fffcp127", {{0x1.fffcp127f, 0, 0}, {0x1.fffcp127f, 1, 1}}, FITS},
   {"plane at x 0x1.fffdfep127",
    {{0x1.fffdfep127f, 0, 0}, {0x1.fffdfep127f, 1, 1}}, FITS},
   {"plane at x 0x1.fffep127", {{0x1.fffep127f, 0, 0}, {0x1.fffep127f, 1, 1}}, FITS},
   {"plane at x FLT_MAX", {{FLT_MAX, 0, 0}, {FLT_MAX, 1, 1}}, FITS},
   {"plane at y FLT_MAX", {{0, FLT_MAX, 0}, {1, FLT_MAX, 1}}, FITS},
   {"plane at z FLT_MAX", {{0, 0, FLT_MAX}, {1, 1, FLT_MAX}}, FITS},
   {"point at FLT_MAX on every axis",
    {{FLT_MAX, FLT_MAX, FLT_MAX}, {FLT_MAX, FLT_MAX, FLT_MAX}}, FITS},
   {"plane at x INFINITY", {{INFINITY, 0, 0}, {INFINITY, 1, 1}}, WIDE},
   /* No origin is lower than -0x1.fep127. */
   {"plane at x -0x1.fep127", {{-0x1.fep127f, 0, 0}, {-0x1.fep127f, 1, 1}}, FITS},
   {"plane at x -0x1.fe0002p127",
    {{-0x1.fe0002p127f, 0, 0}, {-0x1.fe0002p127f, 1, 1}}, WIDE},
   {"plane at x -FLT_MAX", {{-FLT_MAX, 0, 0}, {-FLT_MAX, 1, 1}}, WIDE},
   {"plane at x -INFINITY", {{-INFINITY, 0, 0}, {-INFINITY, 1, 1}}, WIDE},
};

static const struct vk_aabb unit = {{-1, -1, -1}, {1, 1, 1}};

static struct vk_aabb
join(struct vk_aabb a, struct vk_aabb b)
{
   return (struct vk_aabb){
      {fminf(a.min.x, b.min.x), fminf(a.min.y, b.min.y), fminf(a.min.z, b.min.z)},
      {fmaxf(a.max.x, b.max.x), fmaxf(a.max.y, b.max.y), fmaxf(a.max.z, b.max.z)},
   };
}

enum family { M5, GEN1 };
static const char *const families[] = {"M5", "Gen1"};

#define INSTANCES VK_GEOMETRY_TYPE_INSTANCES_KHR
#define AABBS     VK_GEOMETRY_TYPE_AABBS_KHR
#define TRIANGLES VK_GEOMETRY_TYPE_TRIANGLES_KHR

/* A structure and what its last build or update reported. */
struct as {
   enum family family;
   VkGeometryTypeKHR type;
   uint32_t *image;
   struct libagx_gen1_as_metadata *metadata; /* Gen1 keeps it out of the image */
   uint32_t node_status[16], envelope_status;
   uint32_t root[16]; /* the root slot before */
   uint32_t root_job, jobs, leaves, leaf_bound, end_slot, version;
   uint64_t retained_offset, retained_bytes;
   struct vk_aabb bounds;
};

static struct as
create_as(struct context *ctx, enum family family, VkGeometryTypeKHR type)
{
   return (struct as){
      .family = family, .type = type,
      .image = reserve(ctx, IMAGE_BYTES),
      .metadata = reserve(ctx, sizeof(struct libagx_gen1_as_metadata)),
   };
}

static uint32_t
bits(float value)
{
   uint32_t result;
   memcpy(&result, &value, sizeof(result));
   return result;
}

/* Checks a finished structure against `fit`, the fit of its bounds. */
static void
check_as(struct context *ctx, const struct as *as, enum fit fit)
{
   const bool gen1 = as->family == GEN1, instances = as->type == INSTANCES;
   const bool refused = as->envelope_status != 0;
   const uint32_t root_status = as->node_status[as->root_job];
   const uint32_t *h = &as->image[16];

   if (ctx->can_encode) {
      check((root_status != 0) == (fit == WIDE), "root node status %u", root_status);
      check(root_status ? !memcmp(as->image, as->root, sizeof(as->root))
                        : (as->image[0] & 0x80) != 0,
            "root node %swritten", root_status ? "" : "not ");
      for (uint32_t i = 0; i < as->jobs; ++i) {
         check(h[24] != 1 || as->node_status[i] == 0,
               "live header over node %u, which was not written (status %u)", i,
               as->node_status[i]);
      }
   }
   check(refused == (fit == WIDE), "envelope status %u", as->envelope_status);

   const bool live = fit == FITS;
   const uint32_t tail = as->end_slot * 64;
   const uint32_t pointers = instances ? tail + as->leaf_bound * 64 : tail;
   const uint32_t descriptor = instances ? pointers + as->leaf_bound * 16 : tail;
   const uint32_t size = descriptor + 184;
   uint32_t box[6];
   memcpy(box, &as->bounds, sizeof(box));
   for (unsigned a = 0; a < 3; ++a) {
      float lo, hi;
      memcpy(&lo, &box[a], sizeof(lo));
      memcpy(&hi, &box[3 + a], sizeof(hi));
      if (gen1 && hi - lo == 0) { /* its envelope pads flat axes */
         const float pad = fmaxf(fabsf(lo), 1) * 0x1p-16f, above = lo + pad;
         if (isinf(above))
            box[a] = bits(lo - pad);
         else
            box[3 + a] = bits(above);
      }
   }
   if (!live) {
      for (unsigned i = 0; i < 6; ++i)
         box[i] = 0x7fc00000;
   }
   const uint64_t base = va(ctx, as->image);
   const uint32_t want[32] = {
      (instances ? 0x8000f032 : 0x2000f032) | as->version << 24, 0x08000000, size, 0,
      box[0], box[1], box[2], box[3], box[4], box[5], tail, 0,
      descriptor, 0, descriptor, 0, pointers, 0, tail, 0,
      (uint32_t)base, base >> 32, tail, 0, live, 0, 0, 0,
      live || gen1 ? ID : 0, 0, instances ? 0x41d00000 : 0, 0x01000000,
   };
   for (uint32_t i = 0; i < 32; ++i) {
      if (h[i] != want[i]) {
         check(false, "header word %u is %08x, not %08x%s", i, h[i], want[i],
               h[24] == 1 && !live ? ", and the header is live" : "");
         break;
      }
   }

   /* The metadata outlives a refusal: copies and later updates need it. */
   uint64_t retained_offset, retained_bytes;
   if (gen1) {
      check(as->metadata->image_bytes == size, "metadata has %u image bytes, not %u",
            (unsigned)as->metadata->image_bytes, size);
      retained_offset = as->metadata->retained_offset;
      retained_bytes = as->metadata->retained_bytes;
   } else {
      struct libagx_m5_as_metadata metadata;
      memcpy(&metadata, &as->image[size / 4], sizeof(metadata));
      retained_offset = metadata.retained_offset;
      retained_bytes = metadata.retained_bytes;
   }
   check(retained_offset == as->retained_offset && retained_bytes == as->retained_bytes,
         "metadata retains %u bytes at %u, not %u at %u", (unsigned)retained_bytes,
         (unsigned)retained_offset, (unsigned)as->retained_bytes,
         (unsigned)as->retained_offset);

   /* Gen1 serialization trusts this count for its list of BLAS handles, and
    * lists only the instances that were encoded. */
   if (live || gen1) {
      check(as->image[descriptor / 4] == (live ? as->leaves : 0),
            "descriptor counts %u primitives", as->image[descriptor / 4]);
   }
}

struct leaf {
   struct vk_aabb box;
   uint64_t blas; /* of an instance */
   float x;       /* its translation */
};

/* Builds a structure over `count` leaves as the driver does after planning: a
 * leaf node for each of `clusters` equal runs of leaves, below an inner root if
 * there is more than one. An M5 update encodes its nodes after the envelope,
 * and finds the instance tables through the header. */
static void
build(struct context *ctx, struct as *as, const struct leaf *leaves,
      uint32_t count, uint32_t clusters, bool update)
{
   const bool gen1 = as->family == GEN1, instances = as->type == INSTANCES;
   const size_t arena = ctx->used;
   const size_t stride = instances ? sizeof(struct vk_ir_instance_node)
                                   : sizeof(struct vk_ir_aabb_node);
   uint8_t *ir = reserve(ctx, count * stride);
   struct vk_ir_node *boxes = reserve(ctx, (clusters + 1) * sizeof(*boxes));
   struct hk_agx3_leaf_job *jobs = reserve(ctx, (clusters + 1) * sizeof(*jobs));
   struct hk_agx3_envelope_job *env = reserve(ctx, sizeof(*env));
   struct hk_agx3_plan_state *state = reserve(ctx, 64);
   uint32_t *status = reserve(ctx, 64), *envelope_status = reserve(ctx, 4);
   struct hk_m5_refit_args *refit = reserve(ctx, sizeof(*refit));
   memset(status, 0xff, 64);
   *envelope_status = UINT32_MAX;
   assert(clusters <= 8 && count % clusters == 0 && count / clusters <= 8);

   const bool inner = clusters > 1;
   const uint32_t per = count / clusters;
   uint32_t slot = inner ? 3 + clusters : 3;
   as->bounds = leaves[0].box;
   for (uint32_t c = 0; c < clusters; ++c) {
      struct hk_agx3_leaf_job *job = &jobs[inner + c];
      *job = (struct hk_agx3_leaf_job){
         .intermediate_bvh = va(ctx, ir), .output_bvh = va(ctx, as->image),
         .root_slot = inner ? 3 + c : 0, .child_slot = slot, .child_count = per,
         .node_kind = instances ? HK_AGX3_NODE_INSTANCES : HK_AGX3_NODE_AABBS,
      };
      slot += per * 2; /* room for either family's records */
      boxes[1 + c].aabb = leaves[c * per].box;
      for (uint32_t i = 0; i < per; ++i) {
         const uint32_t index = c * per + i;
         const struct leaf *leaf = &leaves[index];
         job->triangle_offsets[i] = index * stride;
         boxes[1 + c].aabb = join(boxes[1 + c].aabb, leaf->box);
         if (instances) {
            struct vk_ir_instance_node *node = (void *)(ir + index * stride);
            *node = (struct vk_ir_instance_node){
               .base.aabb = leaf->box, .base_ptr = leaf->blas,
               .custom_instance_and_mask = 0xff000000u | index, .instance_id = index,
               .otw_matrix = {{{1, 0, 0, leaf->x}, {0, 1, 0, 0}, {0, 0, 1, 0}}},
            };
         } else {
            struct vk_ir_aabb_node *node = (void *)(ir + index * stride);
            *node = (struct vk_ir_aabb_node){
               .base.aabb = leaf->box, .primitive_id = index,
            };
         }
      }
      as->bounds = join(as->bounds, boxes[1 + c].aabb);
   }
   boxes[0].aabb = as->bounds;
   if (inner) {
      jobs[0] = (struct hk_agx3_leaf_job){
         .intermediate_bvh = va(ctx, boxes), .output_bvh = va(ctx, as->image),
         .child_slot = 3, .child_count = clusters, .node_kind = HK_AGX3_NODE_INNER,
      };
      for (uint32_t c = 0; c < clusters; ++c)
         jobs[0].triangle_offsets[c] = (1 + c) * sizeof(*boxes);
   }

   as->root_job = 0;
   as->jobs = clusters + inner;
   as->leaves = as->leaf_bound = count;
   as->end_slot = slot;
   as->version = 3;
   assert(slot * 64 + count * 80 + 184 + LIBAGX_M5_AS_METADATA_BYTES <= IMAGE_BYTES);
   memcpy(as->root, as->image, sizeof(as->root));
   *state = (struct hk_agx3_plan_state){
      .job_count = as->jobs, .groups_y = 1, .groups_z = 1, .next_slot = slot,
      .depth = 1 + inner,
   };
   *env = (struct hk_agx3_envelope_job){
      .bounds = va(ctx, boxes), .output_bvh = va(ctx, as->image), .end_slot = slot,
      .primitive_count = count, .node_count = as->jobs, .depth = 1 + inner,
      .resource_id = ID, .geometry_type = as->type, .leaf_bound = count,
   };

   struct hk_agx3_leaf_args node_push = {
      .jobs = va(ctx, jobs), .status = va(ctx, status), .job_count = as->jobs,
      .counts = va(ctx, state), .leaf_bound = count,
   };
   as->retained_offset = IMAGE_BYTES;
   if (gen1) {
      const struct hk_agx3_envelope_args push = {
         .jobs = va(ctx, env), .status = va(ctx, envelope_status), .job_count = 1,
         .reserved = as->version, .metadata = va(ctx, as->metadata),
         .retained_offset = as->retained_offset,
         .build_flags = HK_AGX3_PLAN_BUILD_ALLOW_UPDATE, .node_bound = as->jobs,
      };
      as->retained_bytes = HK_AGX3_RETAINED_BYTES(as->jobs, count);
      begin(ctx);
      /* A TLAS envelope clears the pointer table that its nodes then fill. */
      if (instances) {
         dispatch(ctx, GEN1_ENVELOPE, &push, sizeof(push), 1);
         compute_barrier(ctx);
      }
      if (ctx->can_encode)
         dispatch(ctx, instances ? GEN1_INSTANCES : GEN1_NODE, &node_push,
                  sizeof(node_push), DIV_ROUND_UP(as->jobs, HK_AGX3_NODE_JOBS_PER_GROUP));
      if (!instances)
         dispatch(ctx, GEN1_ENVELOPE, &push, sizeof(push), 1);
      submit(ctx);
   } else {
      struct hk_m5_envelope_args push = {
         .jobs = va(ctx, env), .status = va(ctx, envelope_status), .job_count = 1,
         .retained_offset = as->retained_offset, .retained_bytes = 512,
      };
      as->retained_bytes = push.retained_bytes;
      if (update) {
         *refit = (struct hk_m5_refit_args){
            .retained = 0x10000, .plan = 0x10100, .retained_offset = as->retained_offset,
            .leaf_bound = count, .node_bound = as->jobs + count,
         };
         push.refits = va(ctx, refit);
         push.retained_offset = push.retained_bytes = 0;
         as->retained_bytes = 0x100 + HK_M5_PLAN_BYTES(refit->node_bound, count);
         node_push.leaf_bound = 0;
      }
      bool encode = ctx->can_encode;
      begin(ctx);
      if (update) {
         dispatch(ctx, M5_ENVELOPE, &push, sizeof(push), 1);
         submit(ctx);
         /* Without a header the nodes would write the instance tables to
          * wherever its memory points. */
         const uint32_t transforms = as->image[26], high = as->image[27];
         if (instances && (transforms != slot * 64 || high)) {
            check(false, "the instance tables are at %x%08x, not %x", high,
                  transforms, slot * 64);
            encode = false;
         }
         begin(ctx);
      }
      if (encode)
         dispatch(ctx, M5_NODE, &node_push, sizeof(node_push),
                  DIV_ROUND_UP(as->jobs, HK_AGX3_NODE_JOBS_PER_GROUP));
      if (!update)
         dispatch(ctx, M5_ENVELOPE, &push, sizeof(push), 1);
      submit(ctx);
   }
   memcpy(as->node_status, status, sizeof(as->node_status));
   as->envelope_status = *envelope_status;
   ctx->used = arena;
}

/* The record, transform and pointer of an instance whose node was encoded. */
static void
check_instance(struct context *ctx, const struct as *tlas, uint32_t record_slot,
               uint32_t index, const struct as *blas, const struct leaf *leaf)
{
   if (!ctx->can_encode)
      return;
   const bool live = blas->envelope_status == 0;
   const uint32_t *record = &tlas->image[record_slot * 16];
   check(record[0] == 26, "instance %u has no record", index);
   check(record[3] == (live ? 0xff : 0), "instance %u of a %s BLAS has mask %02x",
         index, live ? "live" : "refused", record[3]);
   if (live || tlas->family == M5)
      check(record[1] == (live ? ID : 0), "instance %u has structure ID %u", index,
            record[1]);
   const uint32_t *transform = &tlas->image[(tlas->end_slot + index) * 16];
   check(transform[0] == bits(1) && transform[9] == bits(leaf->x),
         "instance %u has no transform in the table", index);
   const uint32_t *pointer =
      &tlas->image[(tlas->end_slot + tlas->leaf_bound) * 16 + index * 4];
   check(pointer[0] == record_slot * 64 + 4 && pointer[2] == 1,
         "instance %u has no pointer in the table", index);
}

static void PRINTFLIKE(1, 2)
set_scope(const char *format, ...)
{
   va_list args;
   va_start(args, format);
   vsnprintf(scope, sizeof(scope), format, args);
   va_end(args);
}

/* One procedural box, then an updatable TLAS with one instance of it, both in
 * zeroed memory and where a live structure was. */
static void
test_builds(struct context *ctx, enum family family)
{
   for (uint32_t r = 0; r < ARRAY_SIZE(rows); ++r) {
      const struct row *row = &rows[r];
      for (unsigned pass = 0; pass < 4; ++pass) {
         const bool reused = pass & 1, update = pass & 2;
         if (update && family == GEN1)
            continue; /* its updates have shaders of their own */
         const char *how = update ? "update" : "build";
         const char *where = reused ? "over a live structure" : "in zeroed memory";
         ctx->used = 0;
         struct as blas = create_as(ctx, family, AABBS);
         struct as tlas = create_as(ctx, family, INSTANCES);
         const struct leaf cube = {unit}, box = {row->box};
         struct leaf instance = {unit, va(ctx, blas.image)};
         if (reused) {
            set_scope("%s %s %s, first", families[family], how, where);
            build(ctx, &blas, &cube, 1, 1, false);
            check_as(ctx, &blas, FITS);
            build(ctx, &tlas, &instance, 1, 1, false);
            check_as(ctx, &tlas, FITS);
            check_instance(ctx, &tlas, 3, 0, &blas, &instance);
         }

         set_scope("%s BLAS %s %s, %s", families[family], how, where, row->name);
         build(ctx, &blas, &box, 1, 1, update);
         check_as(ctx, &blas, row->fit);

         /* An updatable TLAS retains an instance of a refused BLAS, with only
          * the instance's origin for its bounds. Any other drops it. */
         set_scope("%s TLAS %s %s, instance of %s", families[family], how, where,
                   row->name);
         const bool live = blas.envelope_status == 0;
         instance.box = live ? row->box : (struct vk_aabb){{0, 0, 0}, {0, 0, 0}};
         build(ctx, &tlas, &instance, 1, 1, update);
         check_as(ctx, &tlas, live ? row->fit : FITS);
         check_instance(ctx, &tlas, 3, 0, &blas, &instance);
      }
   }
}

/* Instances of an ordinary cube, two of them so far apart that the TLAS is too
 * wide: first all in one node, then in nodes of their own, which do fit. */
static void
test_wide_tlas(struct context *ctx, enum family family)
{
   for (unsigned pass = 0; pass < 4; ++pass) {
      const bool split = pass & 1, update = pass & 2;
      if (update && family == GEN1)
         continue;
      set_scope("%s TLAS %s, cubes at 0, 5 and +-3e38, %s", families[family],
                update ? "update" : "build", split ? "a node each" : "one node");
      ctx->used = 0;
      struct as blas = create_as(ctx, family, AABBS);
      struct as tlas = create_as(ctx, family, INSTANCES);
      const struct leaf cube = {unit};
      build(ctx, &blas, &cube, 1, 1, false);
      check_as(ctx, &blas, FITS);

      static const float x[4] = {0, 5, -3e38f, 3e38f};
      struct leaf instances[4];
      for (unsigned i = 0; i < 4; ++i) {
         instances[i] = (struct leaf){
            {{x[i] - 1, -1, -1}, {x[i] + 1, 1, 1}}, va(ctx, blas.image), x[i],
         };
      }
      const uint32_t nodes = split ? 4 : 1;
      build(ctx, &tlas, instances, 4, nodes, update);
      check_as(ctx, &tlas, WIDE);
      for (unsigned i = 0; split && i < 4; ++i) {
         if (ctx->can_encode)
            check(tlas.node_status[1 + i] == 0, "node %u has status %u", i,
                  tlas.node_status[1 + i]);
         check_instance(ctx, &tlas, 3 + nodes + 2 * i, i, &blas, &instances[i]);
      }

      /* Within range again, the update leaves a structure that works. */
      set_scope("%s TLAS %s, cubes back at 0, 5, 10 and 15, %s", families[family],
                update ? "update" : "build", split ? "a node each" : "one node");
      for (unsigned i = 0; i < 4; ++i) {
         const float at = i * 5.0f;
         instances[i].x = at;
         instances[i].box = (struct vk_aabb){{at - 1, -1, -1}, {at + 1, 1, 1}};
      }
      build(ctx, &tlas, instances, 4, nodes, update);
      check_as(ctx, &tlas, FITS);
      for (unsigned i = 0; i < 4; ++i)
         check_instance(ctx, &tlas, 3 + (split ? nodes : 0) + 2 * i, i, &blas,
                        &instances[i]);
   }
}

/* The Gen1 refit: leaf nodes from new leaves, then the inner levels and the
 * envelope in one workgroup. A large update encodes its lower inner levels in
 * dispatches of their own: `split` does so for the only level here. */
static void
refit_gen1(struct context *ctx, struct as *as, const struct vk_aabb *boxes,
           bool split)
{
   const size_t arena = ctx->used;
   const uint32_t clusters = as->leaves;
   struct vk_ir_aabb_node *ir = reserve(ctx, clusters * sizeof(*ir));
   struct hk_agx3_refit_state *refit = reserve(ctx, sizeof(*refit));
   struct vk_aabb *bounds = reserve(ctx, as->jobs * sizeof(*bounds));
   struct vk_ir_header *header = reserve(ctx, sizeof(*header));
   uint32_t *status = reserve(ctx, 64), *envelope_status = reserve(ctx, 4);
   uint32_t *counters = reserve(ctx, 64);
   memset(status, 0xff, 64);
   *envelope_status = UINT32_MAX;
   header->active_leaf_count = clusters;
   as->bounds = boxes[0];
   for (uint32_t i = 0; i < clusters; ++i) {
      ir[i] = (struct vk_ir_aabb_node){.base.aabb = boxes[i], .primitive_id = i};
      as->bounds = join(as->bounds, boxes[i]);
   }
   memcpy(as->root, as->image, sizeof(as->root));
   as->metadata->image_bytes = 0;
   *refit = (struct hk_agx3_refit_state){
      .dispatch = {1, 1, 1}, .job_count = as->jobs,
      .retained = va(ctx, as->image) + as->retained_offset, .end_slot = as->end_slot,
   };
   const struct hk_agx3_refit_encode_args encode = {
      .refit = va(ctx, refit), .bounds = va(ctx, bounds),
      .intermediate_bvh = va(ctx, ir), .output_bvh = va(ctx, as->image),
      .status = va(ctx, status),
   };
   const struct hk_agx3_refit_top_args top = {
      .refit = va(ctx, refit), .counters = va(ctx, counters),
      .bounds = va(ctx, bounds), .output_bvh = va(ctx, as->image),
      .status = va(ctx, status), .envelope_status = va(ctx, envelope_status),
      .metadata = va(ctx, as->metadata), .header = va(ctx, header),
      .retained_offset = as->retained_offset, .leaf_bound = as->leaf_bound,
      .node_bound = as->jobs, .resource_id = ID, .geometry_type = as->type,
      .build_flags = HK_AGX3_PLAN_BUILD_ALLOW_UPDATE,
      .top_levels = split ? 0 : HK_AGX3_REFIT_LEVELS,
      .flags = HK_AGX3_REFIT_TOP_KEEP_RETAINED,
   };
   const struct hk_agx3_refit_args level = {
      .refit = va(ctx, refit), .bounds = va(ctx, bounds),
      .output_bvh = va(ctx, as->image), .leaf_bound = as->leaf_bound,
      .node_bound = as->jobs, .geometry_type = as->type,
      .phase = HK_AGX3_REFIT_INNER, .status = va(ctx, status), .level = 0,
   };
   begin(ctx);
   dispatch(ctx, GEN1_REFIT_ENCODE, &encode, sizeof(encode), 1);
   compute_barrier(ctx);
   if (split) {
      dispatch(ctx, GEN1_REFIT_INNER, &level, sizeof(level), 1);
      compute_barrier(ctx);
   }
   dispatch(ctx, GEN1_REFIT_TOP, &top, sizeof(top), 1);
   submit(ctx);
   memcpy(as->node_status, status, sizeof(as->node_status));
   as->envelope_status = *envelope_status;
   ctx->used = arena;
}

static struct as
create_gen1_refit(struct context *ctx, uint32_t clusters)
{
   struct as as = create_as(ctx, GEN1, AABBS);
   const bool inner = clusters > 1;
   as.jobs = clusters + inner;
   as.root_job = as.jobs - 1;
   as.leaves = as.leaf_bound = clusters;
   as.end_slot = 3 + 2 * clusters;
   as.version = 2;
   as.retained_offset = IMAGE_BYTES / 2;
   as.retained_bytes = HK_AGX3_RETAINED_BYTES(as.jobs, clusters);
   assert(as.end_slot * 64 + 184 <= as.retained_offset &&
          as.retained_offset + as.retained_bytes <= IMAGE_BYTES);

   uint8_t *retained = (uint8_t *)as.image + as.retained_offset;
   *(struct hk_agx3_retained_state *)retained = (struct hk_agx3_retained_state){
      .job_count = as.jobs, .root_job = as.root_job, .end_slot = as.end_slot,
      .depth = 1 + inner, .active_leaves = clusters, .leaf_jobs = clusters,
      .inner_jobs = inner,
   };
   struct hk_agx3_retained_job *jobs = (void *)(retained + HK_AGX3_RETAINED_STATE_BYTES);
   uint32_t *offsets = (void *)(retained + HK_AGX3_RETAINED_OFFSETS(as.jobs));
   for (uint32_t c = 0; c < clusters; ++c) {
      jobs[c] = (struct hk_agx3_retained_job){
         .root_slot = inner ? 3 + c : 0, .child_slot = 3 + clusters + c,
         .kind_count = 1 | HK_AGX3_NODE_AABBS << 4, .first = c,
         .parent = inner ? as.root_job : UINT32_MAX, .position = c,
      };
      offsets[c] = c * sizeof(struct vk_ir_aabb_node);
   }
   if (inner) {
      uint32_t *levels = (void *)(retained + HK_AGX3_RETAINED_LEVELS(as.jobs, clusters));
      jobs[as.root_job] = (struct hk_agx3_retained_job){
         .child_slot = 3, .kind_count = clusters | HK_AGX3_NODE_INNER << 4,
         .parent = UINT32_MAX, .position = as.root_job,
      };
      levels[0] = 1;
      levels[HK_AGX3_RETAINED_LEVEL_BYTES / 4] = as.root_job;
   }
   *as.metadata = (struct libagx_gen1_as_metadata){
      .native_base = va(ctx, as.image), .retained_offset = as.retained_offset,
      .retained_bytes = as.retained_bytes, .leaf_bound = as.leaf_bound,
      .node_bound = as.jobs, .version = LIBAGX_GEN1_AS_METADATA_VERSION,
   };
   return as;
}

/* What prepare leaves for the indirect launches of an update of two leaf jobs
 * under one inner job, which encodes `levels` levels by level. */
static void
test_gen1_refit_grids(struct context *ctx)
{
   static const uint32_t levels[] = {0, 1, 4, HK_AGX3_REFIT_LEVELS};
   for (unsigned t = 0; t < 2 * ARRAY_SIZE(levels); ++t) {
      const uint32_t level = levels[t / 2];
      const bool indirect = !(t & 1);
      ctx->used = 0;
      struct as as = create_gen1_refit(ctx, 2);
      struct hk_agx3_refit_state *refit = reserve(ctx, sizeof(*refit));
      uint32_t *counters = reserve(ctx, 64);
      uint32_t (*grids)[6] = reserve(ctx, (HK_AGX3_REFIT_GRID_COUNT + 1) * sizeof(*grids));
      static_assert(sizeof(*grids) == HK_AGX3_REFIT_GRID_BYTES, "six words");
      memset(grids, 0xff, (HK_AGX3_REFIT_GRID_COUNT + 1) * sizeof(*grids));
      memset(counters, 0xff, 64);
      const struct hk_agx3_refit_args prepare = {
         .metadata = va(ctx, as.metadata), .refit = va(ctx, refit),
         .counters = va(ctx, counters), .output_bvh = va(ctx, as.image),
         .grids = indirect ? va(ctx, grids) : 0, .leaf_bound = as.leaf_bound,
         .node_bound = as.jobs, .phase = HK_AGX3_REFIT_PREPARE,
         .geometry_type = as.type, .level = level,
      };
      begin(ctx);
      dispatch(ctx, GEN1_REFIT, &prepare, sizeof(prepare), 1);
      submit(ctx);

      set_scope("Gen1 prepare of %u levels%s", level, indirect ? "" : ", no grids");
      check(refit->dispatch[0] == 1 && refit->job_count == as.jobs &&
               refit->retained == va(ctx, as.image) + as.retained_offset &&
               refit->end_slot == as.end_slot,
            "refit state is wrong");
      check(counters[0] == (level ? UINT32_MAX : 0), "arrival counter is %u", counters[0]);
      for (uint32_t g = 0; g <= HK_AGX3_REFIT_GRID_COUNT; ++g) {
         uint32_t expect[6];
         memset(expect, 0xff, sizeof(expect));
         if (indirect && g < HK_AGX3_REFIT_GRID_COUNT) {
            /* One workgroup of leaf jobs; propagation only when the inner job
             * is past the levels, its level's launch only when it is not. */
            const uint32_t local = g == HK_AGX3_REFIT_GRID_ENCODE
                                      ? HK_AGX3_REFIT_ENCODE_GROUP_SIZE
                                      : HK_AGX3_REFIT_GROUP_SIZE;
            const bool launch = g == HK_AGX3_REFIT_GRID_ENCODE      ? true
                                : g == HK_AGX3_REFIT_GRID_PROPAGATE ? !level
                                : g == HK_AGX3_REFIT_GRID_LEVEL     ? level
                                                                    : false;
            const uint32_t grid[6] = {launch ? local : 0, 1, 1, local, 1, 1};
            memcpy(expect, grid, sizeof(expect));
         }
         check(!memcmp(grids[g], expect, sizeof(expect)),
               "grid %u is {%u, %u, %u, %u, %u, %u}", g, grids[g][0], grids[g][1],
               grids[g][2], grids[g][3], grids[g][4], grids[g][5]);
      }
   }
}

/* A fused update prepares while its leaf pass still runs: prepare may touch
 * neither the header, nor the leaf ids at the start of the encode scratch, nor
 * anything else there but its own state. An unfused one prepares while the
 * direct encoder runs: it may touch its counters and launch geometries too, but
 * neither the bounds nor the statuses, which are the encoder's. */
static void
test_gen1_prepare_writes(struct context *ctx, bool fused)
{
   enum { CLUSTERS = 2, HEADER_BYTES = 256 };
   ctx->used = 0;
   struct as as = create_gen1_refit(ctx, CLUSTERS);
   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(CLUSTERS, &layout));
   static_assert(sizeof(struct vk_ir_header) <= HEADER_BYTES, "header room");
   const size_t bytes = HEADER_BYTES + layout.encode_bytes;
   uint8_t *scratch = reserve(ctx, bytes);
   uint8_t *expect = malloc(bytes);
   assert(expect);
   memset(scratch, 0xa5, bytes);
   memset(expect, 0xa5, bytes);
   /* As hk_agx3_fill_refit_args() has it, with the inner job left to
    * propagation when unfused. */
   const uint64_t encode = va(ctx, scratch) + HEADER_BYTES;
   const struct hk_agx3_refit_args prepare = {
      .metadata = va(ctx, as.metadata), .header = va(ctx, scratch),
      .refit = encode + layout.state, .bounds = encode + layout.jobs,
      .output_bvh = va(ctx, as.image), .status = encode + layout.node_status,
      .leaf_bound = as.leaf_bound, .node_bound = as.jobs,
      .phase = HK_AGX3_REFIT_PREPARE, .geometry_type = as.type,
      .counters = fused ? 0 : encode + layout.nodes,
      .grids = fused ? 0 : encode + layout.refit_grids,
      .level = fused ? HK_AGX3_REFIT_LEVELS : 0,
   };
   begin(ctx);
   dispatch(ctx, GEN1_REFIT, &prepare, sizeof(prepare), 1);
   submit(ctx);

   set_scope("Gen1 prepare of %s update", fused ? "a fused" : "an unfused");
   const struct hk_agx3_refit_state state = {
      .dispatch = {1, 1, 1}, .job_count = as.jobs,
      .retained = va(ctx, as.image) + as.retained_offset, .end_slot = as.end_slot,
      .leaf_bound = as.leaf_bound,
   };
   memcpy(expect + HEADER_BYTES + layout.state, &state, sizeof(state));
   if (!fused) {
      memset(expect + HEADER_BYTES + layout.nodes, 0, as.jobs * sizeof(uint32_t));
      /* test_gen1_refit_grids() checks what these hold. */
      memcpy(expect + HEADER_BYTES + layout.refit_grids,
             scratch + HEADER_BYTES + layout.refit_grids,
             HK_AGX3_REFIT_GRID_COUNT * HK_AGX3_REFIT_GRID_BYTES);
   }
   for (size_t i = 0; i < bytes; ++i) {
      if (scratch[i] != expect[i]) {
         check(false, "byte %zu of the scratch is 0x%02x, not 0x%02x", i,
               scratch[i], expect[i]);
         break;
      }
   }
   free(expect);
}

/* The M5 refit straight from vertices, which writes its envelope last. */
struct m5_refit {
   struct hk_m5_direct_refit_task *task;
   struct hk_m5_direct_refit_range *ranges;
   uint32_t *status, *envelope_status;
   uint8_t *bounds;
   float (*vertices)[4];
};

static void
refit_m5(struct context *ctx, struct as *as, const struct m5_refit *refit,
         const struct vk_aabb *boxes)
{
   as->bounds = boxes[0];
   for (uint32_t i = 0; i < as->leaves; ++i) {
      memcpy(refit->vertices[i * 3], &boxes[i].min, 12);
      memcpy(refit->vertices[i * 3 + 1], &boxes[i].max, 12);
      memcpy(refit->vertices[i * 3 + 2], &boxes[i].min, 12);
      as->bounds = join(as->bounds, boxes[i]);
   }
   memcpy(as->root, as->image, sizeof(as->root));
   memset(&as->image[as->end_slot * 16 + 184 / 4], 0,
          sizeof(struct libagx_m5_as_metadata));
   memset(refit->status, 0xff, 64);
   *refit->envelope_status = UINT32_MAX;
   const struct hk_m5_direct_refit_args push = {
      .tasks = va(ctx, refit->task), .ranges = va(ctx, refit->ranges), .count = 1,
   };
   begin(ctx);
   dispatch(ctx, M5_REFIT, &push, sizeof(push), 1);
   submit(ctx);
   memcpy(as->node_status, refit->status, sizeof(as->node_status));
   as->envelope_status = *refit->envelope_status;
}

static struct as
create_m5_refit(struct context *ctx, uint32_t clusters, struct m5_refit *refit)
{
   struct as as = create_as(ctx, M5, TRIANGLES);
   const bool inner = clusters > 1;
   as.jobs = clusters + inner;
   as.root_job = as.jobs - 1;
   as.leaves = as.leaf_bound = clusters;
   as.end_slot = 3 + 3 * clusters;
   as.version = 3;
   as.retained_offset = IMAGE_BYTES;

   const uint32_t node_bound = clusters + as.jobs;
   const uint32_t root_offset = clusters * sizeof(struct vk_ir_triangle_node);
   as.retained_bytes = HK_M5_PLAN_BYTES(node_bound, clusters);
   uint8_t *plan = reserve(ctx, as.retained_bytes);
   struct vk_bvh_geometry_data *geometry = reserve(ctx, sizeof(*geometry));
   *refit = (struct m5_refit){
      .task = reserve(ctx, sizeof(*refit->task)),
      .ranges = reserve(ctx, 2 * sizeof(*refit->ranges)),
      .status = reserve(ctx, 64), .envelope_status = reserve(ctx, 4),
      .bounds = reserve(ctx, root_offset + as.jobs * sizeof(struct vk_ir_box_node)),
      .vertices = reserve(ctx, clusters * 3 * sizeof(*refit->vertices)),
   };
   *geometry = (struct vk_bvh_geometry_data){
      .data = va(ctx, refit->vertices), .stride = sizeof(*refit->vertices),
      .vertex_format = VK_FORMAT_R32G32B32_SFLOAT, .index_format = VK_INDEX_TYPE_NONE_KHR,
   };
   *(struct hk_agx3_plan_state *)plan = (struct hk_agx3_plan_state){
      .job_count = as.jobs, .next_slot = as.end_slot, .depth = 1 + inner,
      .saved_offsets = clusters, .saved_positions = HK_M5_PLAN_LEAF_INDEX_VERSION,
   };
   *(struct hk_agx3_envelope_job *)(plan + HK_M5_PLAN_ENVELOPE) =
      (struct hk_agx3_envelope_job){
         .bounds = root_offset + as.root_job * sizeof(struct vk_ir_box_node),
         .end_slot = as.end_slot, .primitive_count = clusters, .node_count = as.jobs,
         .depth = 1 + inner, .geometry_type = TRIANGLES, .leaf_bound = clusters,
      };
   struct hk_m5_retained_job *jobs = (void *)(plan + HK_M5_PLAN_JOBS(node_bound));
   for (uint32_t j = 0; j < as.jobs; ++j) {
      const bool root = j == as.root_job;
      jobs[j] = (struct hk_m5_retained_job){
         .ir_offset = root_offset + j * sizeof(struct vk_ir_box_node), .leaf_job = j,
         .parent_word = (uint64_t)(root ? UINT32_MAX : as.root_job) << 1 | 1,
         .root_slot = root ? 0 : 3 + j, .child_slot = 3 + clusters + 2 * j,
         .child_count = 1, .node_kind = HK_AGX3_NODE_LEAF,
         .triangle_offsets = {j * sizeof(struct vk_ir_triangle_node)},
      };
   }
   if (inner) {
      struct hk_m5_retained_job *root = &jobs[as.root_job];
      root->child_slot = 3;
      root->child_count = clusters;
      root->node_kind = HK_AGX3_NODE_INNER;
      for (uint32_t c = 0; c < clusters; ++c)
         root->triangle_offsets[c] = jobs[c].ir_offset;
   }
   *refit->task = (struct hk_m5_direct_refit_task){
      .plan = va(ctx, plan), .intermediate_bvh = va(ctx, refit->bounds),
      .output_bvh = va(ctx, as.image),
      .arrivals = va(ctx, plan + HK_M5_PLAN_ARRIVALS(node_bound)),
      .node_status = va(ctx, refit->status),
      .envelope_status = va(ctx, refit->envelope_status),
      .geometries = va(ctx, geometry), .geometry_count = 1,
      .retained_offset = as.retained_offset, .retained_bytes = as.retained_bytes,
      .node_bound = node_bound, .retained_root_offset = root_offset,
      .root_offset = root_offset,
      .resource_id = ID, .max_groups = 1,
   };
   refit->ranges[0].work_count = clusters | HK_M5_DIRECT_REFIT_LEAF_INDEX_BIT;
   refit->ranges[1].first_group = 1;
   return as;
}

/* Update an ordinary structure to each row and back, first when its root is a
 * leaf node and then when only one of the root's two children moves. */
static void
test_refits(struct context *ctx, enum family family)
{
   for (unsigned pass = 0; pass < (family == GEN1 ? 3 : 2); ++pass) {
      const uint32_t clusters = pass ? 2 : 1;
      const char *what = pass == 0   ? "its only node"
                         : pass == 1 ? "one of two nodes"
                                     : "one of two nodes, by level";
      for (uint32_t r = 0; r < ARRAY_SIZE(rows); ++r) {
         const struct row *row = &rows[r];
         ctx->used = 0;
         struct m5_refit m5 = {0};
         struct as as = family == GEN1 ? create_gen1_refit(ctx, clusters)
                                       : create_m5_refit(ctx, clusters, &m5);
         uint32_t *first = malloc(IMAGE_BYTES);
         assert(first);

         for (unsigned step = 0; step < 3; ++step) {
            const enum fit fit = step == 1 ? row->fit : FITS;
            const struct vk_aabb boxes[2] = {
               clusters > 1 || step != 1 ? unit : row->box, step == 1 ? row->box : unit,
            };
            set_scope("%s refit of %s, %s%s", families[family], what, row->name,
                      step == 0 ? ", before" : step == 2 ? ", and back" : "");
            if (family == GEN1)
               refit_gen1(ctx, &as, boxes, pass == 2);
            else
               refit_m5(ctx, &as, &m5, boxes);
            check_as(ctx, &as, fit);
            if (step == 0)
               memcpy(first, as.image, IMAGE_BYTES);
         }
         check(!memcmp(first, as.image, IMAGE_BYTES),
               "the update back does not restore the image");
         free(first);
      }
   }
}

static void
test_gen1_null_blas_instance(struct context *ctx)
{
   set_scope("GEN1 TLAS build with null BLAS instance");
   ctx->used = 0;
   struct as tlas = create_as(ctx, GEN1, INSTANCES);
   const struct leaf inst = {unit, 0, 0.0f};
   build(ctx, &tlas, &inst, 1, 1, false);
   check_as(ctx, &tlas, FITS);
   /* Single-node TLAS places its first instance record at slot 3 (offset 192). */
   const uint32_t *rec = tlas.image + 3 * 16;
   check(rec[0] == 26u, "record marker is %u, not 26", rec[0]);
   check(rec[1] == 0u, "null BLAS root_flags is %u, not 0", rec[1]);
   check(rec[3] == 0u, "null BLAS inst_mask is %u, not 0", rec[3]);
   for (unsigned i = 0; i < 6; ++i)
      check(rec[16 + i] == 0u, "null BLAS bounds[%u] is 0x%x, not 0", i, rec[16 + i]);
   check(rec[22] == 0u && rec[23] == 0u, "null BLAS address words are non-zero");
}

static void
test_gen1_refit_invalid_metadata(struct context *ctx)
{
   enum { CASE_VERSION, CASE_RETAINED_ZERO, CASE_BASE_ZERO, CASE_JOB_OVERFLOW, CASE_COUNT };
   static const char *const names[CASE_COUNT] = {
      "version=0", "retained_bytes=0", "native_base=0", "job_count>node_bound",
   };
   for (unsigned c = 0; c < CASE_COUNT; ++c) {
      ctx->used = 0;
      struct as as = create_gen1_refit(ctx, 2);
      if (c == CASE_VERSION)
         as.metadata->version = 0;
      else if (c == CASE_RETAINED_ZERO)
         as.metadata->retained_bytes = 0;
      else if (c == CASE_BASE_ZERO)
         as.metadata->native_base = 0;
      else if (c == CASE_JOB_OVERFLOW) {
         struct hk_agx3_retained_state *saved =
            (void *)((uint8_t *)as.image + as.retained_offset);
         saved->job_count = as.jobs + 1;
      }

      struct hk_agx3_refit_state *refit = reserve(ctx, sizeof(*refit));
      uint32_t *counters = reserve(ctx, 64);
      uint32_t (*grids)[6] = reserve(ctx, HK_AGX3_REFIT_GRID_COUNT * sizeof(*grids));
      memset(refit, 0xff, sizeof(*refit));
      memset(counters, 0xa5, 64);
      memset(grids, 0xff, HK_AGX3_REFIT_GRID_COUNT * sizeof(*grids));
      const struct hk_agx3_refit_args prepare = {
         .metadata = va(ctx, as.metadata), .refit = va(ctx, refit),
         .counters = va(ctx, counters), .output_bvh = va(ctx, as.image),
         .grids = va(ctx, grids), .leaf_bound = as.leaf_bound,
         .node_bound = as.jobs, .phase = HK_AGX3_REFIT_PREPARE,
         .geometry_type = as.type, .level = HK_AGX3_REFIT_LEVELS,
      };
      begin(ctx);
      dispatch(ctx, GEN1_REFIT, &prepare, sizeof(prepare), 1);
      submit(ctx);

      set_scope("Gen1 prepare rejects invalid metadata (%s)", names[c]);
      check(refit->job_count == 0u && refit->retained == 0u &&
               refit->dispatch[0] == 0u,
            "refit state not zeroed: jobs=%u retained=0x%llx dispatch=%u",
            refit->job_count, (unsigned long long)refit->retained,
            refit->dispatch[0]);
      for (unsigned g = 0; g < HK_AGX3_REFIT_GRID_COUNT; ++g) {
         check(grids[g][0] == 0u && grids[g][1] == 1u && grids[g][2] == 1u,
               "grid %u not zeroed: {%u, %u, %u}", g, grids[g][0],
               grids[g][1], grids[g][2]);
      }
      for (unsigned i = 0; i < 16; ++i)
         check(counters[i] == 0xa5a5a5a5u, "counters[%u] modified to 0x%x", i, counters[i]);
   }
}

static float
test_bf16_down(float x)
{
   uint32_t u = bits(x);
   if ((u & 0x7fffffffu) == 0u || (u & 0x7f800000u) == 0x7f800000u)
      return x;
   uint32_t hi = u >> 16;
   if ((u & 0x80000000u) != 0u && (u & 0xffffu) != 0u)
      ++hi;
   float out;
   u = hi << 16;
   memcpy(&out, &u, sizeof(out));
   return out;
}

static float
test_bf16_up(float x)
{
   return -test_bf16_down(-x);
}

/* M5 hardware rounds record bounds and ray origin outward to bfloat16 and
 * rounds origin-to-bound distances up to 6 mantissa bits (max finite
 * 0x1.fcp127). Check in binary64 (exact for all bfloat16 values when the
 * difference is near 2^127, with explicit sign check for tiny subtrahends). */
static bool
m5_margin_stays_finite(float r_lo, float r_hi, float o)
{
   const float b_lo = test_bf16_down(r_lo);
   const float b_hi = test_bf16_up(r_hi);
   const float o_lo = test_bf16_down(o);
   const float o_hi = test_bf16_up(o);
   if (!isfinite(b_lo) || !isfinite(b_hi) || !isfinite(o_lo) || !isfinite(o_hi))
      return false;
   const double max_dist = (double)0x1.fcp127f;
   /* Check exact a - b <= max_dist; when a == max_dist and b < 0, a - b > max_dist
    * even if binary64 would round b away. */
   const double pairs[4][2] = {
      {b_hi, o_lo}, {o_hi, b_hi}, {o_hi, b_lo}, {b_lo, o_lo},
   };
   for (unsigned i = 0; i < 4; ++i) {
      const double a = pairs[i][0], b = pairs[i][1];
      if (a - b > max_dist)
         return false;
      if (a == max_dist && b < 0.0)
         return false;
      if (b == -max_dist && a > 0.0)
         return false;
   }
   return true;
}

/* M5 instance records clamp overflowing BLAS bounds into a lossless margin
 * range while keeping ordinary bounds bit-for-bit identical and leaving M6
 * (HK_M5_LEAF_FLAG_FULL_INSTANCE_BOUNDS) untouched. */
static void
test_m5_instance_record_bounds(struct context *ctx)
{
   static const struct {
      const char *name;
      struct vk_aabb box;
      struct vk_aabb expect_m5;
      bool unchanged;
   } cases[] = {
      /* Ordinary boxes and boxes within +-0x1.fcp127 / span <= 0x1.fcp127:
       * must remain bit-for-bit unchanged. */
      {"ordinary +-1",
       {{-1.0f, -2.5f, 0.25f}, {1.0f, 3.75f, 10.0f}},
       {{-1.0f, -2.5f, 0.25f}, {1.0f, 3.75f, 10.0f}}, true},
      {"row 1 (2^126..1.5*2^127)",
       {{0x1.0p126f, 0.0f, 0.0f}, {0x1.8p127f, 1.0f, 1.0f}},
       {{0x1.0p126f, 0.0f, 0.0f}, {0x1.8p127f, 1.0f, 1.0f}}, true},
      {"row 2 (2^127..0x1.f8p127)",
       {{0x1.0p127f, 0.0f, 0.0f}, {0x1.f8p127f, 1.0f, 1.0f}},
       {{0x1.0p127f, 0.0f, 0.0f}, {0x1.f8p127f, 1.0f, 1.0f}}, true},
      {"exact boundary 0..0x1.fcp127",
       {{0.0f, -0x1.fcp127f, 0.0f}, {0x1.fcp127f, 0.0f, 1.0f}},
       {{0.0f, -0x1.fcp127f, 0.0f}, {0x1.fcp127f, 0.0f, 1.0f}}, true},
      /* #3739 / #3849 M5 hardware overflow cases: adjusted inward. */
      {"row 3 (2^127..0x1.fffcp127)",
       {{0x1.0p127f, 0.0f, 0.0f}, {0x1.fffcp127f, 1.0f, 1.0f}},
       {{0x1.0p127f, 0.0f, 0.0f}, {0x1.fcp127f, 1.0f, 1.0f}}, false},
      {"row 4 (2^127..FLT_MAX)",
       {{0x1.0p127f, 0.0f, 0.0f}, {FLT_MAX, 1.0f, 1.0f}},
       {{0x1.0p127f, 0.0f, 0.0f}, {0x1.fcp127f, 1.0f, 1.0f}}, false},
      {"row 6a (0..FLT_MAX)",
       {{0.0f, 0.0f, 0.0f}, {FLT_MAX, 1.0f, 1.0f}},
       {{0x1.0p120f, 0.0f, 0.0f}, {0x1.fcp127f, 1.0f, 1.0f}}, false},
      {"row 6b (-1..FLT_MAX)",
       {{-1.0f, 0.0f, 0.0f}, {FLT_MAX, 1.0f, 1.0f}},
       {{0x1.0p120f, 0.0f, 0.0f}, {0x1.fap127f, 1.0f, 1.0f}}, false},
      {"row 10 (-2^120..0x1.fcfffep127)",
       {{-0x1.0p120f, 0.0f, 0.0f}, {0x1.fcfffep127f, 1.0f, 1.0f}},
       {{0x1.0p120f, 0.0f, 0.0f}, {0x1.fap127f, 1.0f, 1.0f}}, false},
      {"row 11 (-2^123..0x1.ec0002p127)",
       {{-0x1.0p123f, 0.0f, 0.0f}, {0x1.ec0002p127f, 1.0f, 1.0f}},
       {{-0x1.cp122f, 0.0f, 0.0f}, {0x1.ecp127f, 1.0f, 1.0f}}, false},
      {"row 12 (-2^127..0x1.fffp126)",
       {{-0x1.0p127f, 0.0f, 0.0f}, {0x1.fffp126f, 1.0f, 1.0f}},
       {{-0x1.f8p126f, 0.0f, 0.0f}, {0x1.f8p126f, 1.0f, 1.0f}}, false},
      {"row 13 (-0x1.fep127..0)",
       {{0.0f, -0x1.fep127f, 0.0f}, {1.0f, 0.0f, 1.0f}},
       {{0.0f, -0x1.fcp127f, 0.0f}, {1.0f, -0x1.0p120f, 1.0f}}, false},
      {"all three axes extreme (checks yzx rotation)",
       {{0x1.0p127f, -0x1.0p127f, 0x1.fep127f},
        {FLT_MAX, 0x1.fffp126f, FLT_MAX}},
       {{0x1.0p127f, -0x1.f8p126f, 0x1.fcp127f},
        {0x1.fcp127f, 0x1.f8p126f, 0x1.fcp127f}}, false},
      {"below -0x1.fcp127",
       {{-0x1.fep127f, 0.0f, 0.0f}, {-0x1.fdp127f, 1.0f, 1.0f}},
       {{-0x1.fcp127f, 0.0f, 0.0f}, {-0x1.fcp127f, 1.0f, 1.0f}}, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      ctx->used = 0;
      struct as blas = create_as(ctx, M5, AABBS);
      struct as tlas = create_as(ctx, M5, INSTANCES);
      const struct leaf box = {cases[i].box};
      const struct leaf inst = {cases[i].box, va(ctx, blas.image)};

      set_scope("M5 instance record bounds, %s", cases[i].name);
      build(ctx, &blas, &box, 1, 1, false);
      check_as(ctx, &blas, FITS);
      build(ctx, &tlas, &inst, 1, 1, false);
      check_as(ctx, &tlas, FITS);
      check_instance(ctx, &tlas, 3, 0, &blas, &inst);

      /* Slot 3 record holds BLAS bounds at words 16..21 (+64..+87). */
      const uint32_t *rec = &tlas.image[3 * 16];
      const float *exp_lo = &cases[i].expect_m5.min.x;
      const float *exp_hi = &cases[i].expect_m5.max.x;
      const float *in_lo = &cases[i].box.min.x;
      const float *in_hi = &cases[i].box.max.x;
      for (unsigned a = 0; a < 3; ++a) {
         check(rec[16 + a] == bits(exp_lo[a]),
               "axis %u min is 0x%08x, expected 0x%08x", a,
               rec[16 + a], bits(exp_lo[a]));
         check(rec[19 + a] == bits(exp_hi[a]),
               "axis %u max is 0x%08x, expected 0x%08x", a,
               rec[19 + a], bits(exp_hi[a]));
         float r_lo, r_hi;
         memcpy(&r_lo, &rec[16 + a], 4);
         memcpy(&r_hi, &rec[19 + a], 4);
         check(r_lo <= r_hi, "axis %u inverted: %a > %a", a, r_lo, r_hi);
         const float lo_rep = fmaxf(in_lo[a], -0x1.fep127f);
         const float hi_rep = fminf(in_hi[a], 0x1.fep127f);
         check(m5_margin_stays_finite(r_lo, r_hi, 0.0f),
               "axis %u overflows margin at origin", a);
         if (lo_rep <= hi_rep) {
            check(m5_margin_stays_finite(r_lo, r_hi, lo_rep),
                  "axis %u overflows margin at lo=%a", a, lo_rep);
            check(m5_margin_stays_finite(r_lo, r_hi, hi_rep),
                  "axis %u overflows margin at hi=%a", a, hi_rep);
         }
      }

      /* Verify M6 (HK_M5_LEAF_FLAG_FULL_INSTANCE_BOUNDS) preserves exact BLAS
       * header bounds unchanged in the instance record. */
      if (!cases[i].unchanged) {
         set_scope("M6 full instance record bounds, %s", cases[i].name);
         struct vk_ir_instance_node *ir = reserve(ctx, sizeof(*ir));
         struct hk_agx3_leaf_job *job = reserve(ctx, sizeof(*job));
         struct hk_agx3_plan_state *state = reserve(ctx, sizeof(*state));
         uint32_t *status = reserve(ctx, 4);
         uint32_t *m6_img = reserve(ctx, IMAGE_BYTES);
         *ir = (struct vk_ir_instance_node){
            .base.aabb = cases[i].box, .base_ptr = va(ctx, blas.image),
            .otw_matrix = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}},
            .custom_instance_and_mask = 0xffu << 24,
         };
         *job = (struct hk_agx3_leaf_job){
            .intermediate_bvh = va(ctx, ir), .output_bvh = va(ctx, m6_img),
            .root_slot = 0, .child_slot = 3, .child_count = 1,
            .node_kind = HK_AGX3_NODE_INSTANCES,
         };
         *state = (struct hk_agx3_plan_state){
            .job_count = 1, .groups_y = 1, .groups_z = 1, .next_slot = 5, .depth = 1,
         };
         *status = UINT32_MAX;
         const struct hk_agx3_leaf_args push = {
            .jobs = va(ctx, job), .status = va(ctx, status), .job_count = 1,
            .counts = va(ctx, state), .leaf_bound = 1,
            .flags = HK_M5_LEAF_FLAG_G18_AABB | HK_M5_LEAF_FLAG_FULL_INSTANCE_BOUNDS,
         };
         begin(ctx);
         dispatch(ctx, M5_NODE, &push, sizeof(push), 1);
         submit(ctx);
         check(*status == 0, "M6 encode status %u", *status);
         const uint32_t *m6_rec = &m6_img[3 * 16];
         for (unsigned a = 0; a < 3; ++a) {
            check(m6_rec[16 + a] == bits(in_lo[a]),
                  "M6 axis %u min changed: 0x%08x != 0x%08x", a,
                  m6_rec[16 + a], bits(in_lo[a]));
            check(m6_rec[19 + a] == bits(in_hi[a]),
                  "M6 axis %u max changed: 0x%08x != 0x%08x", a,
                  m6_rec[19 + a], bits(in_hi[a]));
         }
      }
   }
}

int
main(void)
{
   struct context ctx = {0};
   if (!init(&ctx)) {
      puts("A Vulkan CPU device with clustered subgroups is required");
      return 77;
   }

   for (enum family family = M5; family <= GEN1; ++family) {
      test_builds(&ctx, family);
      test_wide_tlas(&ctx, family);
      if (ctx.can_encode)
         test_refits(&ctx, family);
   }
   if (ctx.can_encode) {
      test_m5_instance_record_bounds(&ctx);
      test_gen1_null_blas_instance(&ctx);
      test_gen1_refit_grids(&ctx);
      test_gen1_prepare_writes(&ctx, true);
      test_gen1_prepare_writes(&ctx, false);
      test_gen1_refit_invalid_metadata(&ctx);
   }

   finish(&ctx);
   printf("%u checks failed\n", failures);
   return failures ? 1 : 0;
}
