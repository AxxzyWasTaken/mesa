/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Position fetch on GEN1 reads a table with the vertices of every triangle. An
 * indirect build fills it from its IR leaves (vertex_table.comp), going through
 * all places a leaf could have. A place that the build left alone still has a
 * leaf of an earlier build in the same scratch memory. Its vertices must not
 * get into the entry of a triangle of the new build.
 *
 * Run the leaf and table shaders of two builds, one after the other in the same
 * scratch memory, on a Vulkan CPU device (Lavapipe) as the driver records them.
 * Cover direct and indirect builds with and without ALLOW_UPDATE, geometries
 * with fewer triangles than their maximum or none at all, and inactive
 * triangles.
 */

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bvh/hk_build_interface.h"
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

static const uint32_t leaf_spv[] = {
#include "bvh/hk_agx3_gen1_batch_build_leaf.spv.h"
};
static const uint32_t table_spv[] = {
#include "bvh/hk_vertex_table.spv.h"
};
static const uint32_t table_geometry_spv[] = {
#include "bvh/hk_vertex_table_geometry.spv.h"
};

enum pipe { LEAF, LEAF_UPDATEABLE, TABLE, TABLE_GEOMETRY, PIPE_COUNT };

static const struct {
   const uint32_t *code;
   size_t size;
} shaders[PIPE_COUNT] = {
   [LEAF] = {leaf_spv, sizeof(leaf_spv)},
   [LEAF_UPDATEABLE] = {leaf_spv, sizeof(leaf_spv)},
   [TABLE] = {table_spv, sizeof(table_spv)},
   [TABLE_GEOMETRY] = {table_geometry_spv, sizeof(table_geometry_spv)},
};

enum {
   GEOMETRIES = 3,
   MAX_TRIANGLES = 80, /* of a random geometry */
   MAX_PLACES = 256,
   VERTICES_OFFSET = ALIGN_POT(16 + 4 * GEOMETRIES, 16),
   GUARD_ENTRIES = 4,
   PUSH_BYTES = 128,
   POISON = 0xa5,
};

typedef float triangle[3][3];

struct leaf_task { /* hk_gen1_leaf_task */
   struct leaf_args leaf;
   uint32_t first, count;
};

struct table_args { /* hk_vertex_table_args */
   uint64_t leaves, table;
   uint32_t leaf_count, geometry_count, vertices_offset, leaf_stride;
   uint64_t header;
   uint32_t dense, pad;
};

/* All memory the shaders use. */
struct memory {
   /* Scratch memory, the same for both builds. */
   struct vk_ir_header header;
   uint32_t ids[MAX_PLACES];
   alignas(64) struct vk_ir_triangle_node leaves[MAX_PLACES];

   /* The inputs of a build. */
   alignas(64) triangle vertices[GEOMETRIES][MAX_PLACES];
   float transform[12];
   struct vk_build_range_info ranges[GEOMETRIES];

   alignas(8) struct leaf_task leaf_tasks[GEOMETRIES + MAX_PLACES];
   struct hk_vertex_table_geometry_args table_tasks[GEOMETRIES];
   uint32_t table_group_ends[GEOMETRIES];

   alignas(16) uint32_t directory[4];
   struct {
      uint32_t header[4], bases[ALIGN_POT(GEOMETRIES, 4)];
      triangle entries[MAX_PLACES + GUARD_ENTRIES];
   } table;
};
static_assert(offsetof(struct memory, table.entries) - offsetof(struct memory, table) ==
              VERTICES_OFFSET, "the entries follow the bases");

struct context {
   VkInstance instance;
   VkPhysicalDevice physical;
   VkDevice device;
   VkQueue queue;
   VkCommandPool pool;
   VkCommandBuffer cmd;
   VkBuffer buffer;
   VkDeviceMemory allocation;
   VkPipelineLayout layout;
   VkPipeline pipes[PIPE_COUNT];
   uint32_t lanes;
   struct memory *map;
   uint64_t address;
};

static bool
select_device(struct context *ctx, uint32_t *family)
{
   VkPhysicalDevice devices[16];
   uint32_t count = ARRAY_SIZE(devices);
   if (vkEnumeratePhysicalDevices(ctx->instance, &count, devices) < 0)
      return false;

   const VkSubgroupFeatureFlags operations =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_BALLOT_BIT;
   for (uint32_t i = 0; i < count; ++i) {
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
      if (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU ||
          props.properties.apiVersion < VK_API_VERSION_1_2 ||
          !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
          (subgroup.supportedOperations & operations) != operations)
         continue;
      vkGetPhysicalDeviceFeatures2(devices[i], &features);
      if (!features.features.shaderInt16 || !features.features.shaderInt64 ||
          !f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess ||
          !f12.shaderInt8 || !f12.bufferDeviceAddress || !f12.scalarBlockLayout)
         continue;

      VkQueueFamilyProperties queues[16];
      uint32_t queue_count = ARRAY_SIZE(queues);
      vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, queues);
      for (uint32_t q = 0; q < queue_count; ++q) {
         if (!(queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT))
            continue;
         *family = q;
         ctx->physical = devices[i];
         ctx->lanes = subgroup.subgroupSize;
         printf("Executing on %s, %u lanes\n", props.properties.deviceName, ctx->lanes);
         return true;
      }
   }
   return false;
}

static bool
init(struct context *ctx)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&instance_info, NULL, &ctx->instance) != VK_SUCCESS)
      return false;
   uint32_t family = 0;
   if (!select_device(ctx, &family)) {
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .storageBuffer8BitAccess = VK_TRUE, .shaderInt8 = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE, .scalarBlockLayout = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = (void *)&f12, .storageBuffer16BitAccess = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .shaderInt16 = VK_TRUE, .shaderInt64 = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f11,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue_info,
      .pEnabledFeatures = &features,
   };
   VK_OK(vkCreateDevice(ctx->physical, &device_info, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, family, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pool_info, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &cmd_info, &ctx->cmd));

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sizeof(struct memory),
      .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &buffer_info, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   VkPhysicalDeviceMemoryProperties mem;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mem);
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < mem.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << type)) ||
           (mem.memoryTypes[type].propertyFlags & want) != want))
      ++type;
   assert(type < mem.memoryTypeCount);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo memory_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags,
      .allocationSize = req.size, .memoryTypeIndex = type,
   };
   VK_OK(vkAllocateMemory(ctx->device, &memory_info, NULL, &ctx->allocation));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->allocation, 0));
   VK_OK(vkMapMemory(ctx->device, ctx->allocation, 0, VK_WHOLE_SIZE, 0,
                     (void **)&ctx->map));
   const VkBufferDeviceAddressInfo address_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &address_info);

   const VkPushConstantRange push = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = PUSH_BYTES,
   };
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &push,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &layout_info, NULL, &ctx->layout));

   for (unsigned p = 0; p < PIPE_COUNT; ++p) {
      const VkShaderModuleCreateInfo module_info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = shaders[p].size, .pCode = shaders[p].code,
      };
      VkShaderModule module;
      VK_OK(vkCreateShaderModule(ctx->device, &module_info, NULL, &module));
      const uint32_t constants[] = {
         ctx->lanes, p == LEAF_UPDATEABLE ? VK_BUILD_FLAG_ALWAYS_ACTIVE : 0,
      };
      const VkSpecializationMapEntry entries[] = {
         {SUBGROUP_SIZE_ID, 0, 4}, {BUILD_FLAGS_ID, 4, 4},
      };
      const VkSpecializationInfo special = {
         .mapEntryCount = 2, .pMapEntries = entries,
         .dataSize = sizeof(constants), .pData = constants,
      };
      const VkComputePipelineCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main",
            .pSpecializationInfo = p <= LEAF_UPDATEABLE ? &special : NULL,
         },
         .layout = ctx->layout,
      };
      VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info, NULL,
                                     &ctx->pipes[p]));
      vkDestroyShaderModule(ctx->device, module, NULL);
   }
   return true;
}

static void
fini(struct context *ctx)
{
   for (unsigned p = 0; p < PIPE_COUNT; ++p)
      vkDestroyPipeline(ctx->device, ctx->pipes[p], NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->allocation, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

static uint64_t
va(const struct context *ctx, const void *ptr)
{
   return ctx->address + ((const uint8_t *)ptr - (const uint8_t *)ctx->map);
}

static void
run(struct context *ctx, enum pipe pipe, const void *push, size_t size, uint32_t groups)
{
   assert(size <= PUSH_BYTES);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &begin));
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipes[pipe]);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, push);
   vkCmdDispatch(ctx->cmd, groups, 1, 1);
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &submit, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

struct counts {
   uint32_t real[GEOMETRIES], max[GEOMETRIES];
};

struct build {
   struct counts counts;
   bool indirect, updateable;
   unsigned inactive; /* one triangle in this many, or 0 for none */
   unsigned number;   /* tells the vertices of the builds apart */
};

/* A direct build is recorded with the real counts. */
static uint32_t
bound(const struct build *b, unsigned g)
{
   return b->indirect ? b->counts.max[g] : b->counts.real[g];
}

static uint32_t
places(const struct build *b)
{
   uint32_t total = 0;
   for (unsigned g = 0; g < GEOMETRIES; ++g)
      total += bound(b, g);
   assert(total <= MAX_PLACES);
   return total;
}

static bool
is_inactive(const struct build *b, uint32_t primitive)
{
   return b->inactive && primitive % b->inactive == b->inactive - 1;
}

/* Every coordinate of both builds is another number, exact in a float. */
static void
get_triangle(const struct build *b, unsigned g, uint32_t primitive, triangle out)
{
   for (unsigned i = 0; i < 9; ++i)
      out[i / 3][i % 3] = (float)((b->number << 20) + (g << 16) + primitive * 9 + i);
   if (is_inactive(b, primitive))
      out[1][0] = NAN;
}

static struct vk_bvh_geometry_data
geometry_data(const struct context *ctx, const struct build *b, unsigned g)
{
   uint32_t first = 0;
   for (unsigned i = 0; i < g; ++i)
      first += bound(b, i);
   return (struct vk_bvh_geometry_data){
      .data = va(ctx, ctx->map->vertices[g]),
      .transform = va(ctx, ctx->map->transform),
      .geometry_id = g | (g == 1 ? VK_GEOMETRY_OPAQUE : 0),
      .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .first_id = first,
      .stride = sizeof(float[3]),
      .vertex_format = VK_FORMAT_R32G32B32_SFLOAT,
      .index_format = VK_INDEX_TYPE_NONE_KHR,
   };
}

/* hk_gen1_build_leaves_batched() */
static void
build_leaves(struct context *ctx, const struct build *b)
{
   struct memory *m = ctx->map;
   static const float identity[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
   memcpy(m->transform, identity, sizeof(identity));
   m->header = (struct vk_ir_header){
      .min_bounds = {0x7fffffff, 0x7fffffff, 0x7fffffff},
      .max_bounds = {(int32_t)0x80000000, (int32_t)0x80000000, (int32_t)0x80000000},
   };

   uint32_t tasks = 0;
   for (unsigned g = 0; g < GEOMETRIES; ++g) {
      for (uint32_t p = 0; p < b->counts.real[g]; ++p)
         get_triangle(b, g, p, m->vertices[g][p]);
      m->ranges[g] = (struct vk_build_range_info){.primitive_count = b->counts.real[g]};
      const struct leaf_args leaf = {
         .bvh = va(ctx, m->leaves), .header = va(ctx, &m->header), .ids = va(ctx, m->ids),
         .geom_data = geometry_data(ctx, b, g),
         .indirect = b->indirect ? va(ctx, &m->ranges[g]) : 0,
         /* vk_dense_indirect_leaf_count() */
         .leaf_count = b->indirect && b->updateable ? places(b) : 0,
         .indirect_stride = sizeof(m->ranges[0]),
      };
      for (uint32_t first = 0; first < bound(b, g); first += ctx->lanes) {
         assert(tasks < ARRAY_SIZE(m->leaf_tasks));
         m->leaf_tasks[tasks++] = (struct leaf_task){
            leaf, first, MIN2(bound(b, g) - first, ctx->lanes),
         };
      }
   }
   const uint64_t push[2] = {va(ctx, m->leaf_tasks), 0};
   run(ctx, b->updateable ? LEAF_UPDATEABLE : LEAF, push, sizeof(push), tasks);
}

/* hk_vertex_tables_build() */
static void
build_table(struct context *ctx, const struct build *b)
{
   struct memory *m = ctx->map;
   const uint32_t header[4] = {
      LIBAGX_GEN1_VERTEX_TABLE_MAGIC, GEOMETRIES, VERTICES_OFFSET, places(b),
   };
   memset(&m->table, POISON, sizeof(m->table));
   if (b->indirect) {
      memcpy(m->table.header, header, sizeof(header));
      for (unsigned g = 0; g < GEOMETRIES; ++g)
         m->table.bases[g] = geometry_data(ctx, b, g).first_id;
      const struct table_args args = {
         .leaves = va(ctx, m->leaves), .table = va(ctx, &m->table),
         .leaf_count = places(b), .geometry_count = GEOMETRIES,
         .vertices_offset = VERTICES_OFFSET,
         .leaf_stride = sizeof(struct vk_ir_triangle_node),
         .header = va(ctx, &m->header), .dense = b->updateable,
      };
      run(ctx, TABLE, &args, sizeof(args), DIV_ROUND_UP(places(b), 64));
      return;
   }

   uint32_t groups = 0;
   for (unsigned g = 0; g < GEOMETRIES; ++g) {
      m->table_tasks[g] = (struct hk_vertex_table_geometry_args){
         .geometry = geometry_data(ctx, b, g), .table = va(ctx, &m->table),
         .directory = g == 0 ? va(ctx, m->directory) : 0,
         .primitive_count = b->counts.real[g],
      };
      memcpy(m->table_tasks[g].header, header, sizeof(header));
      groups += MAX2(DIV_ROUND_UP(b->counts.real[g], 64), 1);
      m->table_group_ends[g] = groups;
   }
   const struct hk_vertex_table_geometry_batch_args args = {
      .tasks = va(ctx, m->table_tasks), .group_ends = va(ctx, m->table_group_ends),
      .count = GEOMETRIES,
   };
   run(ctx, TABLE_GEOMETRY, &args, sizeof(args), groups);
}

static bool
is_poison(const void *data, size_t size)
{
   for (size_t i = 0; i < size; ++i) {
      if (((const uint8_t *)data)[i] != POISON)
         return false;
   }
   return true;
}

/* Check the table after `b`, whose leaves are still in the scratch memory. */
static bool
check_table(struct context *ctx, const struct build *b, char problem[160])
{
   struct memory *m = ctx->map;
   build_table(ctx, b);
   if (!is_poison(m->table.entries[places(b)], GUARD_ENTRIES * sizeof(triangle))) {
      snprintf(problem, 160, "writes past the table");
      return false;
   }
   for (unsigned g = 0; g < GEOMETRIES; ++g) {
      const uint32_t base = geometry_data(ctx, b, g).first_id;
      if (m->table.bases[g] != base) {
         snprintf(problem, 160, "geometry %u has base %u, not %u", g, m->table.bases[g],
                  base);
         return false;
      }
      for (uint32_t p = 0; p < b->counts.real[g]; ++p) {
         triangle want;
         get_triangle(b, g, p, want);
         if (!is_inactive(b, p) && memcmp(want, m->table.entries[base + p], sizeof(want))) {
            snprintf(problem, 160, "entry %u, triangle %u of geometry %u, has other "
                     "vertices", base + p, p, g);
            return false;
         }
      }
   }
   if (!b->indirect)
      return true;

   /* If two threads of a dispatch write the same entry, either can win. So also
    * run the shader without the leaves of this build: what is left in the other
    * places must not write the entry of a triangle at all. */
   for (uint32_t i = 0; i < places(b); ++i) {
      if (m->ids[i] != VK_BVH_INVALID_NODE)
         m->leaves[i].geometry_id_and_flags = 0xffffff;
   }
   build_table(ctx, b);
   for (unsigned g = 0; g < GEOMETRIES; ++g) {
      const uint32_t base = m->table.bases[g];
      for (uint32_t p = 0; p < b->counts.real[g]; ++p) {
         const triangle *entry = &m->table.entries[base + p];
         if (is_inactive(b, p) || is_poison(entry, sizeof(*entry)))
            continue;
         uint32_t from = 0;
         while (from + 1 < places(b) &&
                memcmp(m->leaves[from].coords, *entry, sizeof(*entry)))
            ++from;
         snprintf(problem, 160, "entry %u, triangle %u of geometry %u, also gets the "
                  "vertices of the old leaf in place %u", base + p, p, g, from);
         return false;
      }
   }
   return true;
}

static uint32_t
random_below(uint32_t *state, uint32_t limit)
{
   *state = *state * 1664525u + 1013904223u;
   return (uint32_t)(((uint64_t)(*state >> 8) * limit) >> 24);
}

static struct counts
random_counts(uint32_t *state)
{
   struct counts c;
   for (unsigned g = 0; g < GEOMETRIES; ++g) {
      c.max[g] = random_below(state, 4) ? random_below(state, MAX_TRIANGLES + 1) : 0;
      const uint32_t kind = random_below(state, 4);
      c.real[g] = kind == 0 ? 0 : kind == 1 ? c.max[g] : random_below(state, c.max[g] + 1);
   }
   return c;
}

static const char *
describe(const struct build *b, char text[96])
{
   const uint32_t *real = b->counts.real, *max = b->counts.max;
   int n = snprintf(text, 96, "%s%s {%u, %u, %u}", b->updateable ? "updateable " : "",
                    b->indirect ? "indirect" : "direct", real[0], real[1], real[2]);
   if (b->indirect)
      n += snprintf(text + n, 96 - n, " of {%u, %u, %u}", max[0], max[1], max[2]);
   if (b->inactive)
      snprintf(text + n, 96 - n, ", 1 in %u inactive", b->inactive);
   return text;
}

int
main(void)
{
   struct context ctx = {0};
   setvbuf(stdout, NULL, _IOLBF, BUFSIZ);
   if (!init(&ctx)) {
      puts("Skipping: no Vulkan CPU device with the required features");
      return 77;
   }

   /* An earlier build and a later one. */
   static const struct counts fixed[][2] = {
      /* Place 20 has triangle 10 of geometry 1, whose new entry is 60. */
      {{{10, 90}, {10, 90}}, {{10, 50}, {50, 50}}},
      /* The same from a place far behind the entry. */
      {{{150, 50}, {150, 50}}, {{50, 20}, {50, 150}}},
      /* Geometries without triangles, and one that cannot have any. */
      {{{0, 40, 60}, {0, 40, 60}}, {{20, 0, 50}, {20, 30, 50}}},
      {{{30, 5, 60}, {30, 5, 60}}, {{4, 0, 70}, {25, 0, 70}}},
      {{{10, 20, 30}, {10, 20, 30}}, {{0, 0, 0}, {30, 20, 10}}},
      /* As many triangles as there can be: only inactive ones leave gaps. */
      {{{64, 64, 64}, {64, 64, 64}}, {{100, 60, 32}, {100, 60, 32}}},
   };
   enum { RANDOM = 58, SHAPES = ARRAY_SIZE(fixed) + RANDOM, KINDS = 1 << 5, SHOWN = 4 };
   uint32_t seed = 3851;
   unsigned total[4] = {0}, failed[4] = {0};

   for (unsigned shape = 0; shape < SHAPES; ++shape) {
      struct counts counts[2];
      for (unsigned i = 0; i < 2; ++i)
         counts[i] = shape < ARRAY_SIZE(fixed) ? fixed[shape][i] : random_counts(&seed);
      for (unsigned kind = 0; kind < KINDS; ++kind) {
         const struct build earlier = {
            .counts = counts[0], .number = 1, .indirect = kind & 1, .updateable = kind & 2,
         };
         const struct build later = {
            .counts = counts[1], .number = 2, .indirect = kind & 4, .updateable = kind & 8,
            .inactive = kind & 16 ? 5 : 0,
         };
         memset(ctx.map, POISON, sizeof(*ctx.map));
         build_leaves(&ctx, &earlier);
         build_leaves(&ctx, &later);

         char problem[160], text[2][96];
         const unsigned group = kind >> 2 & 3;
         ++total[group];
         if (check_table(&ctx, &later, problem))
            continue;
         if (failed[group]++ < SHOWN)
            printf("FAIL %s, then %s: %s\n", describe(&earlier, text[0]),
                   describe(&later, text[1]), problem);
      }
   }
   fini(&ctx);

   static const char *const groups[4] = {
      "direct", "indirect", "updateable direct", "updateable indirect",
   };
   bool any = false;
   for (unsigned i = 0; i < 4; ++i) {
      printf("%s builds after another one: %u of %u wrong\n", groups[i], failed[i], total[i]);
      any |= failed[i] != 0;
   }
   return any;
}
