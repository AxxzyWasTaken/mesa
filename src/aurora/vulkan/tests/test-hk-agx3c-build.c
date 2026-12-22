/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Run the production AGX3C build SPIR-V on a Vulkan CPU device. Every plan is
 * checked against a host model of the two collapses, from the common binary
 * BVH alone, so the planners are not only compared with each other.
 */

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bvh/hk_build_interface.h"
#include "hk_agx3_as_layout.h"
#include "libagx/agx3c_as_metadata.h"
#include "vulkan/runtime/bvh/vk_bvh_defines.h"

#define VK_OK(expr) do { \
   VkResult status = (expr); \
   if (status != VK_SUCCESS) { \
      fprintf(stderr, "%s failed (%d)\n", #expr, status); \
      abort(); \
   } \
} while (0)

static const uint32_t plan_spv[] = {
#include "bvh/hk_agx3c_legacy_plan.spv.h"
};
static const uint32_t plan_pairs_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_pairs.spv.h"
};
static const uint32_t plan_fused_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_fused.spv.h"
};
static const uint32_t node_spv[] = {
#include "bvh/hk_agx3c_legacy_leaf.spv.h"
};
static const uint32_t envelope_spv[] = {
#include "bvh/hk_agx3c_legacy_envelope.spv.h"
};

enum { ARENA_BYTES = 32 * 1024 * 1024 };
enum planner { PLAN, PLAN_PAIRS, PLAN_FUSED, PLAN_COUNT };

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
   VkPipeline plan[PLAN_COUNT], node, envelope;
   uint8_t *map;
   uint64_t address;
   size_t used;
   bool can_encode;
};

static uint64_t
align_up(uint64_t v, uint64_t a)
{
   return (v + a - 1) & ~(a - 1);
}

static void *
alloc_arena(struct context *ctx, size_t bytes, size_t align, uint64_t *gpu)
{
   size_t off = (size_t)align_up(ctx->used, align);
   assert(off + bytes <= ARENA_BYTES);
   ctx->used = off + bytes;
   if (gpu)
      *gpu = ctx->address + off;
   return ctx->map + off;
}

static VkPipeline
make_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes)
{
   const VkShaderModuleCreateInfo mod_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes,
      .pCode = spv,
   };
   VkShaderModule mod;
   VK_OK(vkCreateShaderModule(ctx->device, &mod_info, NULL, &mod));
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = mod,
         .pName = "main",
      },
      .layout = ctx->layout,
   };
   VkPipeline pipe;
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info, NULL,
                                  &pipe));
   vkDestroyShaderModule(ctx->device, mod, NULL);
   return pipe;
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
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_BALLOT_BIT;

   for (uint32_t i = 0; i < count && !ctx->physical; ++i) {
      VkPhysicalDeviceSubgroupProperties subgroup = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &subgroup,
      };
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      };
      VkPhysicalDeviceVulkan11Features f11 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
         .pNext = &f12,
      };
      VkPhysicalDeviceFeatures2 features = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
         .pNext = &f11,
      };
      vkGetPhysicalDeviceProperties2(devices[i], &props);
      vkGetPhysicalDeviceFeatures2(devices[i], &features);
      if (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU ||
          props.properties.apiVersion < VK_API_VERSION_1_2 ||
          !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
          (subgroup.supportedOperations & required) != required ||
          !features.features.shaderInt16 || !features.features.shaderInt64 ||
          !f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess ||
          !f12.shaderInt8 || !f12.bufferDeviceAddress || !f12.scalarBlockLayout)
         continue;

      uint32_t qcount = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &qcount, NULL);
      VkQueueFamilyProperties *queues = calloc(qcount, sizeof(*queues));
      assert(queues || !qcount);
      if (qcount)
         vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &qcount, queues);
      for (uint32_t q = 0; q < qcount; ++q) {
         if (queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            *family = q;
            ctx->physical = devices[i];
            /* Encoding reduces over the eight lanes of a node. */
            const VkSubgroupFeatureFlags encode =
               VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
            ctx->can_encode = subgroup.subgroupSize >= 8 &&
                              (subgroup.supportedOperations & encode) == encode;
            printf("Executing AGX3C build SPIR-V on %s (subgroupSize=%u)\n",
                   props.properties.deviceName, subgroup.subgroupSize);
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
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo inst = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&inst, NULL, &ctx->instance) != VK_SUCCESS)
      return false;

   uint32_t family = 0;
   if (!select_device(ctx, &family)) {
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .storageBuffer8BitAccess = VK_TRUE,
      .shaderInt8 = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
      .scalarBlockLayout = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = (void *)&f12,
      .storageBuffer16BitAccess = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .shaderInt16 = VK_TRUE,
      .shaderInt64 = VK_TRUE,
   };
   const VkDeviceCreateInfo dinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f11,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qinfo,
      .pEnabledFeatures = &features,
   };
   VK_OK(vkCreateDevice(ctx->physical, &dinfo, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, family, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pinfo = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = family,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pinfo, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo ainfo = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &ainfo, &ctx->cmd));

   const VkBufferCreateInfo binfo = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = ARENA_BYTES,
      .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &binfo, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   VkPhysicalDeviceMemoryProperties mem;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mem);
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t mtype = 0;
   while (mtype < mem.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << mtype)) ||
           (mem.memoryTypes[mtype].propertyFlags & want) != want))
      ++mtype;
   assert(mtype < mem.memoryTypeCount);
   const VkMemoryAllocateFlagsInfo mflags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo minfo = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &mflags,
      .allocationSize = req.size,
      .memoryTypeIndex = mtype,
   };
   VK_OK(vkAllocateMemory(ctx->device, &minfo, NULL, &ctx->memory));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->memory, 0));
   VK_OK(vkMapMemory(ctx->device, ctx->memory, 0, ARENA_BYTES, 0,
                     (void **)&ctx->map));
   const VkBufferDeviceAddressInfo addr_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &addr_info);
   assert(ctx->address != 0);

   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = sizeof(struct hk_agx3_plan_args),
   };
   const VkPipelineLayoutCreateInfo linfo = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pc,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &linfo, NULL, &ctx->layout));
   ctx->plan[PLAN] = make_pipeline(ctx, plan_spv, sizeof(plan_spv));
   ctx->plan[PLAN_PAIRS] =
      make_pipeline(ctx, plan_pairs_spv, sizeof(plan_pairs_spv));
   ctx->plan[PLAN_FUSED] =
      make_pipeline(ctx, plan_fused_spv, sizeof(plan_fused_spv));
   ctx->envelope = make_pipeline(ctx, envelope_spv, sizeof(envelope_spv));
   if (ctx->can_encode)
      ctx->node = make_pipeline(ctx, node_spv, sizeof(node_spv));
   return true;
}

static void
fini(struct context *ctx)
{
   for (unsigned i = 0; i < PLAN_COUNT; ++i)
      vkDestroyPipeline(ctx->device, ctx->plan[i], NULL);
   vkDestroyPipeline(ctx->device, ctx->envelope, NULL);
   vkDestroyPipeline(ctx->device, ctx->node, NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkUnmapMemory(ctx->device, ctx->memory);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

#define NONE       UINT32_MAX
#define UPDATE     VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR
#define FAST_BUILD VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR
#define TRIANGLES  VK_GEOMETRY_TYPE_TRIANGLES_KHR
#define AABBS      VK_GEOMETRY_TYPE_AABBS_KHR
#define INSTANCES  VK_GEOMETRY_TYPE_INSTANCES_KHR

/* The planner only stores the image address. */
#define IMAGE_ADDRESS UINT64_C(0x1234567400)

enum shape { BALANCED, RANDOM, SKEWED };
enum opacity {
   OPAQUE,      /* every geometry is opaque, and the build says so */
   UNHINTED,    /* as OPAQUE, but the build does not say so */
   MIXED,       /* runs of opaque and non-opaque triangles */
   HINT_WINS,   /* as MIXED, but the build claims one opacity */
};

struct node {
   uint32_t child[2];
   float lo[3], hi[3];
   uint32_t records; /* leaves or pairs below, without saturation */
   uint8_t opacities; /* bit 0: some opaque, bit 1: some not */
   bool opaque, pair;
};

/* A common binary BVH: nodes [0, leaves) are leaves, then internal ones. */
struct tree {
   VkGeometryTypeKHR type;
   enum opacity opacity;
   uint32_t leaves, active, internals, node_bound, slot_bound;
   uint32_t *numbers; /* internal nodes in shuffled order, the root last */
   struct node *nodes;
   uint64_t ir, header;
   struct vk_ir_header *header_map;
   uint8_t *ir_map;
};

static uint32_t
hash(uint32_t x)
{
   x = (x ^ (x >> 16)) * 0x45d9f3bu;
   x = (x ^ (x >> 16)) * 0x45d9f3bu;
   return x ^ (x >> 16);
}

static uint32_t
leaf_stride(VkGeometryTypeKHR type)
{
   return type == INSTANCES ? sizeof(struct vk_ir_instance_node)
          : type == AABBS   ? sizeof(struct vk_ir_aabb_node)
                            : sizeof(struct vk_ir_triangle_node);
}

static uint32_t
node_offset(const struct tree *t, uint32_t id)
{
   const uint32_t root_offset = t->leaves * leaf_stride(t->type);
   return id < t->leaves
             ? id * leaf_stride(t->type)
             : root_offset + (id - t->leaves) * sizeof(struct vk_ir_box_node);
}

static uint32_t
ir_id(const struct tree *t, uint32_t id)
{
   if (id == NONE)
      return VK_BVH_INVALID_NODE;
   const uint32_t type = id >= t->leaves      ? vk_ir_node_internal
                         : t->type == INSTANCES ? vk_ir_node_instance
                         : t->type == AABBS     ? vk_ir_node_aabb
                                                : vk_ir_node_triangle;
   return node_offset(t, id) | type;
}

static uint32_t
root_id(const struct tree *t)
{
   return t->leaves + t->internals - 1;
}

/* Small integer coordinates, so that every box area is exact in a float. */
static void
make_leaf(struct tree *t, uint32_t id)
{
   struct node *n = &t->nodes[id];
   *n = (struct node){.child = {NONE, NONE}, .records = 1};
   const bool mixed = t->opacity == MIXED || t->opacity == HINT_WINS;
   n->opaque = !mixed || (hash(id / 5) & 1);
   n->opacities = t->opacity == HINT_WINS || n->opaque ? 1 : 2;

   if (t->type == TRIANGLES) {
      /* Triangles 2q and 2q + 1 are the halves of a quad, and share its
       * diagonal; no two quads touch. */
      const uint32_t q = id / 2;
      const float x = 3 * (q % 32), y = 3 * (q / 32 % 32);
      const float z = 64 * (q / 1024) + hash(q) % 64;
      const float v[4][3] = {{x, y, z}, {x + 1, y, z}, {x, y + 1, z}, {x + 1, y + 1, z}};
      const unsigned corners[2][3] = {{0, 1, 2}, {3, 2, 1}};
      struct vk_ir_triangle_node *ir =
         (struct vk_ir_triangle_node *)(t->ir_map + node_offset(t, id));
      for (unsigned i = 0; i < 3; ++i)
         memcpy(ir->coords[i], v[corners[id & 1][i]], sizeof(ir->coords[i]));
      ir->triangle_id = id;
      ir->geometry_id_and_flags = n->opaque ? VK_GEOMETRY_OPAQUE : 0;
      const float lo[3] = {x, y, z}, hi[3] = {x + 1, y + 1, z};
      memcpy(n->lo, lo, sizeof(lo));
      memcpy(n->hi, hi, sizeof(hi));
   } else {
      for (unsigned a = 0; a < 3; ++a) {
         n->lo[a] = hash(id * 6 + a) % 256;
         n->hi[a] = n->lo[a] + hash(id * 6 + 3 + a) % 16;
      }
   }
}

static uint32_t
make_subtree(struct tree *t, enum shape shape, uint32_t first, uint32_t count)
{
   if (count == 1)
      return first;
   const uint32_t left = shape == BALANCED ? count / 2
                         : shape == SKEWED ? 1
                                           : 1 + hash(first * 31 + count) % (count - 1);
   const uint32_t a = make_subtree(t, shape, first, left);
   const uint32_t b = make_subtree(t, shape, first + left, count - left);
   const uint32_t id = t->leaves + t->numbers[t->internals++];
   struct node *n = &t->nodes[id];
   const struct node *l = &t->nodes[a], *r = &t->nodes[b];
   *n = (struct node){
      .child = {a, b},
      .records = l->records + r->records,
      .opacities = l->opacities | r->opacities,
   };
   for (unsigned i = 0; i < 3; ++i) {
      n->lo[i] = l->lo[i] < r->lo[i] ? l->lo[i] : r->lo[i];
      n->hi[i] = l->hi[i] > r->hi[i] ? l->hi[i] : r->hi[i];
   }
   return id;
}

static void
write_box(struct tree *t, uint32_t id)
{
   const struct node *n = &t->nodes[id];
   struct vk_ir_box_node *box =
      (struct vk_ir_box_node *)(t->ir_map + node_offset(t, id));
   memcpy(&box->base.aabb.min, n->lo, sizeof(n->lo));
   memcpy(&box->base.aabb.max, n->hi, sizeof(n->hi));
   for (unsigned c = 0; c < 2; ++c)
      box->children[c] = ir_id(t, n->child[c]);
}

static void
make_tree(struct context *ctx, struct tree *t, VkGeometryTypeKHR type,
          enum shape shape, enum opacity opacity, uint32_t leaves, uint32_t active)
{
   struct hk_agx3_as_layout layout;
   assert(active && active <= leaves && hk_agx3_as_layout_init(leaves, &layout));
   *t = (struct tree){
      .type = type, .opacity = opacity, .leaves = leaves, .active = active,
      .node_bound = layout.node_bound, .slot_bound = layout.slot_bound,
   };
   ctx->used = 0;
   t->nodes = calloc(layout.node_bound, sizeof(*t->nodes));
   t->numbers = calloc(leaves, sizeof(*t->numbers));
   assert(t->nodes && t->numbers);
   const size_t bytes = node_offset(t, layout.node_bound);
   t->ir_map = alloc_arena(ctx, bytes, 64, &t->ir);
   t->header_map = alloc_arena(ctx, sizeof(*t->header_map), 64, &t->header);
   memset(t->ir_map, 0, bytes);
   memset(t->header_map, 0, sizeof(*t->header_map));

   const uint32_t internals = active > 1 ? active - 1 : 1;
   for (uint32_t i = 0; i < internals; ++i)
      t->numbers[i] = i;
   for (uint32_t i = internals - 1; i > 1; --i) {
      const uint32_t j = hash(i) % i, swap = t->numbers[i - 1];
      t->numbers[i - 1] = t->numbers[j];
      t->numbers[j] = swap;
   }
   /* The last leaves are inactive: no internal node refers to them. */
   for (uint32_t i = 0; i < leaves; ++i)
      make_leaf(t, i);
   if (active == 1) {
      t->nodes[leaves] = t->nodes[0];
      t->nodes[leaves].child[0] = 0;
      t->internals = 1;
   } else {
      make_subtree(t, shape, 0, active);
   }
   assert(t->internals == internals);
   for (uint32_t i = 0; i < internals; ++i)
      write_box(t, leaves + i);
   t->header_map->active_leaf_count = active;
   t->header_map->ir_internal_node_count = internals;
}

static void
free_tree(struct tree *t)
{
   free(t->nodes);
   free(t->numbers);
}

/* Count every pair of siblings that share an edge as one record. */
static uint32_t
pair_records(struct tree *t, uint32_t id)
{
   struct node *n = &t->nodes[id];
   if (id < t->leaves)
      return 1;
   const uint32_t a = n->child[0], b = n->child[1];
   n->pair = b != NONE && a < t->leaves && b < t->leaves && a / 2 == b / 2 &&
             t->nodes[a].opaque == t->nodes[b].opaque;
   n->records = pair_records(t, a) + (b == NONE ? 0 : pair_records(t, b));
   if (n->pair)
      n->records = 1;
   return n->records;
}

/* Whether the subtree fits one native leaf, which holds eight records of one
 * opacity. */
static bool
is_cluster(const struct tree *t, uint32_t id)
{
   const struct node *n = &t->nodes[id];
   return n->records <= 8 && (t->type != TRIANGLES || n->opacities != 3);
}

static uint32_t
model_records(const struct tree *t, uint32_t id, uint32_t *out, uint32_t count)
{
   if (id == NONE)
      return count;
   if (id < t->leaves || t->nodes[id].pair) {
      assert(count < 8);
      out[count++] = id;
      return count;
   }
   count = model_records(t, t->nodes[id].child[0], out, count);
   return model_records(t, t->nodes[id].child[1], out, count);
}

static uint32_t
model_binary(const struct tree *t, uint32_t id, unsigned level, uint32_t *out,
             uint32_t count)
{
   if (level && (level == 3 || is_cluster(t, id))) {
      assert(count < 8);
      out[count++] = id;
      return count;
   }
   count = model_binary(t, t->nodes[id].child[0], level + 1, out, count);
   return model_binary(t, t->nodes[id].child[1], level + 1, out, count);
}

static float
model_area(const struct tree *t, uint32_t id)
{
   const struct node *n = &t->nodes[id];
   const float x = n->hi[0] - n->lo[0], y = n->hi[1] - n->lo[1],
               z = n->hi[2] - n->lo[2];
   return is_cluster(t, id) ? -1.0f : x * (y + z) + y * z;
}

static uint32_t
model_greedy(const struct tree *t, uint32_t id, uint32_t *out)
{
   uint32_t count = 1;
   out[0] = id;
   while (count < 8) {
      uint32_t best = 0;
      for (uint32_t i = 1; i < count; ++i)
         if (model_area(t, out[i]) > model_area(t, out[best]))
            best = i;
      if (model_area(t, out[best]) < 0.0f)
         break;
      const struct node *n = &t->nodes[out[best]];
      memmove(&out[best + 2], &out[best + 1], (count - best - 1) * sizeof(*out));
      out[best] = n->child[0];
      out[best + 1] = n->child[1];
      ++count;
   }
   return count;
}

struct plan {
   enum planner planner;
   uint32_t flags;
   struct hk_agx3_plan_args args;
   struct hk_agx3_plan_state *state;
   struct hk_agx3_envelope_job *envelope;
   struct hk_agx3_plan_node *nodes;
   struct hk_agx3_leaf_job *jobs;
   uint32_t *slot_job; /* the job encoded at each root slot */
   bool *slot_used;
   uint32_t visited, slots;
};

static bool
binary_collapse(uint32_t flags)
{
   return (flags & (UPDATE | FAST_BUILD)) != 0;
}

static void
begin(struct context *ctx, VkPipeline pipeline)
{
   VK_OK(vkResetCommandBuffer(ctx->cmd, 0));
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &info));
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
}

static void
submit(struct context *ctx)
{
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &info, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

static void
run(struct context *ctx, struct plan *p)
{
   /* As hk_m5_schedule_plan(). */
   enum { INIT, LINK, CLASSIFY, EMIT, FINISH, EXPAND = 6, ADVANCE, DRAIN, PREFIX };
   uint32_t phase[16], phases = 0;
   phase[phases++] = INIT;
   if (p->planner != PLAN_FUSED) {
      phase[phases++] = LINK;
      if (binary_collapse(p->flags)) {
         phase[phases++] = CLASSIFY;
         phase[phases++] = EMIT;
         phase[phases++] = FINISH;
      } else {
         if (p->args.leaf_bound > 512) {
            phase[phases++] = PREFIX;
            phase[phases++] = EXPAND;
            for (uint32_t n = 4096; n < p->args.leaf_bound; n *= 8) {
               phase[phases++] = ADVANCE;
               phase[phases++] = EXPAND;
            }
         }
         phase[phases++] = DRAIN;
      }
   }

   begin(ctx, ctx->plan[p->planner]);
   for (uint32_t i = 0; i < phases; ++i) {
      struct hk_agx3_plan_args push = p->args;
      push.phase = phase[i];
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(push), &push);
      const uint32_t threads =
         p->planner == PLAN_FUSED ? 1
         : phase[i] == LINK       ? push.node_bound - push.leaf_bound
         : phase[i] <= EMIT       ? push.node_bound
                                  : 1;
      if (phase[i] == EXPAND)
         vkCmdDispatchIndirect(ctx->cmd, ctx->buffer,
                               push.state - ctx->address + HK_AGX3_PLAN_ENCODE_DISPATCH);
      else
         vkCmdDispatch(ctx->cmd, (threads + 63) / 64, 1, 1);
      const VkMemoryBarrier barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                          VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT,
      };
      vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                              VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                              VK_PIPELINE_STAGE_HOST_BIT,
                           0, 1, &barrier, 0, NULL, 0, NULL);
   }
   submit(ctx);
}

/* Plan the tree into scratch full of garbage, as a build's is. */
static struct plan
plan_tree(struct context *ctx, const struct tree *t, enum planner planner,
          uint32_t flags)
{
   struct plan p = {
      .planner = planner,
      .flags = flags,
      .args = {
         .intermediate_bvh = t->ir,
         .header = t->header,
         .output_bvh = IMAGE_ADDRESS,
         .root_offset = node_offset(t, t->leaves),
         .leaf_bound = t->leaves,
         .node_bound = t->node_bound,
         .slot_bound = t->slot_bound,
         .resource_id = 7,
         .geometry_type = t->type,
         .build_flags = flags,
         .homogeneous_opacity = t->opacity == OPAQUE || t->opacity == HINT_WINS,
      },
   };
   const size_t nodes = t->node_bound * sizeof(*p.nodes);
   const size_t jobs = t->node_bound * sizeof(*p.jobs);
   p.nodes = alloc_arena(ctx, nodes, 64, &p.args.nodes);
   p.jobs = alloc_arena(ctx, jobs, 64, &p.args.jobs);
   p.envelope = alloc_arena(ctx, sizeof(*p.envelope), 64, &p.args.envelope);
   p.state = alloc_arena(ctx, HK_AGX3_M5_PLAN_TAIL_B, 64, &p.args.state);
   memset(p.nodes, 0xcc, nodes);
   memset(p.jobs, 0xdd, jobs);
   memset(p.envelope, 0xbb, sizeof(*p.envelope));
   memset(p.state, 0xaa, HK_AGX3_M5_PLAN_TAIL_B);
   run(ctx, &p);
   return p;
}

/* Check the job for binary node `id` and everything below it. Returns the
 * native levels it spans. */
static uint32_t
check_job(const struct tree *t, struct plan *p, uint32_t id, uint32_t j)
{
   assert(j < p->state->job_count);
   const struct hk_agx3_leaf_job *job = &p->jobs[j];
   const bool leaf = is_cluster(t, id);
   uint32_t child[8];
   const uint32_t count = leaf ? model_records(t, id, child, 0)
                          : binary_collapse(p->flags)
                             ? model_binary(t, id, 0, child, 0)
                             : model_greedy(t, id, child);
   ++p->visited;
   assert(job->intermediate_bvh == t->ir && job->output_bvh == IMAGE_ADDRESS);
   assert(job->child_count == count);
   assert(job->node_kind == (!leaf                  ? HK_AGX3_NODE_INNER
                             : t->type == INSTANCES ? HK_AGX3_NODE_INSTANCES
                             : t->type == AABBS     ? HK_AGX3_NODE_AABBS
                                                    : HK_AGX3_NODE_LEAF));
   for (uint32_t c = 0; c < 8; ++c) {
      const uint32_t pair =
         c < count && leaf && child[c] >= t->leaves ? HK_AGX3_LEAF_PAIR_OFFSET : 0;
      assert(job->triangle_offsets[c] ==
             (c < count ? node_offset(t, child[c]) | pair : 0));
   }

   const uint32_t slots = !leaf                  ? count
                          : t->type == INSTANCES ? 2 * count
                          : t->type == AABBS     ? (48 * count + 63) / 64
                                                 : count + (count + 3) / 4;
   assert(job->child_slot >= 3 && job->child_slot + slots <= t->slot_bound);
   for (uint32_t s = 0; s < slots; ++s) {
      assert(!p->slot_used[job->child_slot + s]);
      p->slot_used[job->child_slot + s] = true;
   }
   p->slots += slots;

   /* What a refit saves: each node's job, and the way up from it. */
   if (p->flags & UPDATE)
      assert(p->nodes[id].job == j);
   uint32_t depth = 0;
   for (uint32_t c = 0; !leaf && c < count; ++c) {
      const uint32_t below =
         check_job(t, p, child[c], p->slot_job[job->child_slot + c]);
      depth = depth > below ? depth : below;
   }
   return depth + 1;
}

static void
check_plan(struct context *ctx, const struct tree *t, enum planner planner,
           uint32_t flags)
{
   const size_t mark = ctx->used;
   struct plan p = plan_tree(ctx, t, planner, flags);
   const uint32_t jobs = p.state->job_count;
   assert(p.state->error == 0);
   assert(jobs && jobs <= t->node_bound);
   p.slot_used = calloc(t->slot_bound, sizeof(*p.slot_used));
   p.slot_job = malloc(t->slot_bound * sizeof(*p.slot_job));
   assert(p.slot_used && p.slot_job);
   memset(p.slot_job, 0xff, t->slot_bound * sizeof(*p.slot_job));
   for (uint32_t j = 0; j < jobs; ++j) {
      assert(p.jobs[j].root_slot < t->slot_bound);
      assert(p.slot_job[p.jobs[j].root_slot] == NONE);
      p.slot_job[p.jobs[j].root_slot] = j;
   }

   const uint32_t root = root_id(t);
   const uint32_t depth = check_job(t, &p, root, p.slot_job[0]);
   assert(p.visited == jobs);
   assert(p.state->next_slot == 3 + p.slots);
   assert(p.state->depth == depth);
   assert(p.state->groups_y == 1 && p.state->groups_z == 1);
   assert(p.state->saved_offsets == 0 && p.state->saved_positions == 0);
   const uint32_t *dispatch =
      (const uint32_t *)((const uint8_t *)p.state + HK_AGX3_PLAN_ENCODE_DISPATCH);
   assert(dispatch[0] ==
          (jobs + HK_AGX3_NODE_JOBS_PER_GROUP - 1) / HK_AGX3_NODE_JOBS_PER_GROUP);
   assert(dispatch[1] == 1 && dispatch[2] == 1);

   const struct hk_agx3_envelope_job *e = p.envelope;
   assert(e->bounds == t->ir + node_offset(t, root));
   assert(e->output_bvh == IMAGE_ADDRESS && e->end_slot == p.state->next_slot);
   assert(e->primitive_count == t->active && e->node_count == jobs);
   assert(e->depth == depth && e->opaque_build_word == 0);
   assert(e->resource_id == 7 && e->geometry_type == t->type);
   assert(e->leaf_bound == t->leaves);

   if (flags & UPDATE) {
      uint32_t *parent = malloc(t->node_bound * sizeof(*parent)), planned = 0;
      assert(parent);
      memset(parent, 0xff, t->node_bound * sizeof(*parent));
      for (uint32_t i = 0; i < t->internals; ++i)
         for (unsigned c = 0; c < 2; ++c)
            if (t->nodes[t->leaves + i].child[c] != NONE)
               parent[t->nodes[t->leaves + i].child[c]] = t->leaves + i;
      for (uint32_t i = 0; i < t->node_bound; ++i) {
         assert(p.nodes[i].parent == parent[i]);
         planned += p.nodes[i].job != NONE;
      }
      assert(planned == jobs);
      free(parent);
   }
   free(p.slot_used);
   free(p.slot_job);
   ctx->used = mark;
}

static void
check_tree(struct context *ctx, VkGeometryTypeKHR type, enum shape shape,
           enum opacity opacity, uint32_t leaves, uint32_t active)
{
   struct tree t;
   make_tree(ctx, &t, type, shape, opacity, leaves, active);
   const uint32_t flags[] = {0, UPDATE, FAST_BUILD, UPDATE | FAST_BUILD};
   for (unsigned f = 0; f < 4; ++f) {
      check_plan(ctx, &t, PLAN, flags[f]);
      if (t.node_bound <= HK_AGX3_PLAN_FUSED_MAX_NODES)
         check_plan(ctx, &t, PLAN_FUSED, flags[f]);
   }
   /* Pairs compare the triangles' own flags. */
   if (type == TRIANGLES && opacity != HINT_WINS) {
      pair_records(&t, root_id(&t));
      check_plan(ctx, &t, PLAN_PAIRS, 0);
   }
   free_tree(&t);
}

/* A plan that fails encodes nothing, whatever it had queued. */
static void
check_failure(struct context *ctx, const struct tree *t, enum planner planner,
              uint32_t flags, uint32_t error)
{
   const size_t mark = ctx->used;
   struct plan p = plan_tree(ctx, t, planner, flags);
   const uint32_t *dispatch =
      (const uint32_t *)((const uint8_t *)p.state + HK_AGX3_PLAN_ENCODE_DISPATCH);
   assert(p.state->error & error);
   assert(p.state->job_count == 0 && dispatch[0] == 0);
   assert(p.envelope->primitive_count == 0);
   assert(p.envelope->opaque_build_word ==
          (error == HK_AGX3_PLAN_EMPTY ? HK_AGX3_PLAN_EMPTY : 0));
   ctx->used = mark;
}

static void
check_failures(struct context *ctx, enum planner planner, uint32_t flags)
{
   struct tree t;
   make_tree(ctx, &t, TRIANGLES, RANDOM, OPAQUE, 100, 100);
   const uint32_t root = root_id(&t);

   /* No active leaf. */
   t.header_map->active_leaf_count = 0;
   t.header_map->ir_internal_node_count = 0;
   check_failure(ctx, &t, planner, flags, HK_AGX3_PLAN_EMPTY);
   t.header_map->active_leaf_count = t.active;
   t.header_map->ir_internal_node_count = t.internals;

   /* Too few slots for the nodes. */
   const uint32_t slot_bound = t.slot_bound;
   t.slot_bound = 40;
   check_failure(ctx, &t, planner, flags, HK_AGX3_PLAN_ALLOCATION);
   t.slot_bound = slot_bound;

   /* A child that is not at a node's offset. */
   struct vk_ir_box_node *box =
      (struct vk_ir_box_node *)(t.ir_map + node_offset(&t, root));
   box->children[1] += 4;
   check_failure(ctx, &t, planner, flags, HK_AGX3_PLAN_INDEX);
   write_box(&t, root);

   /* The root drops the larger of its subtrees, whose nodes then have no way
    * up to it. */
   if (binary_collapse(flags)) {
      const uint32_t *child = t.nodes[root].child;
      const unsigned larger =
         t.nodes[child[0]].records > t.nodes[child[1]].records ? 0 : 1;
      box->children[larger] = VK_BVH_INVALID_NODE;
      check_failure(ctx, &t, planner, flags, HK_AGX3_PLAN_INDEX);
      write_box(&t, root);
   }

   /* Every node has the next one as both of its children. The greedy planner
    * does not look for a second parent, but must still stop. */
   for (uint32_t i = 0; i < t.internals; ++i) {
      struct node *n = &t.nodes[t.leaves + i];
      n->child[0] = n->child[1] = i ? t.leaves + i - 1 : 0;
      write_box(&t, t.leaves + i);
   }
   check_failure(ctx, &t, planner, flags,
                 planner != PLAN_FUSED && !binary_collapse(flags)
                    ? HK_AGX3_PLAN_ALLOCATION : HK_AGX3_PLAN_SHAPE);
   free_tree(&t);

   /* Beside the tree, two nodes that are each other's only child. The root
    * stays the last node. */
   make_tree(ctx, &t, TRIANGLES, RANDOM, OPAQUE, 100, 50);
   const uint32_t a = root_id(&t), b = a + 1;
   t.nodes[a + 2] = t.nodes[a];
   t.nodes[a].child[0] = b;
   t.nodes[b].child[0] = a;
   t.nodes[a].child[1] = t.nodes[b].child[1] = NONE;
   for (uint32_t i = a; i <= a + 2; ++i)
      write_box(&t, i);
   t.internals += 2;
   t.header_map->ir_internal_node_count = t.internals;
   check_failure(ctx, &t, planner, flags, HK_AGX3_PLAN_CYCLE);
   free_tree(&t);
}

/* The words of a nonempty image outside its nodes, given 12 for the area sum
 * of its bounds. */
static void
check_envelope(struct context *ctx, VkGeometryTypeKHR type, uint32_t resource_id)
{
   enum { END_SLOT = 9, LEAVES = 5, PRIMITIVES = 4, NODES = 3, DEPTH = 2 };
   const bool instances = type == INSTANCES;
   const uint32_t tail = END_SLOT * 64, pointers = tail + LEAVES * 64;
   const uint32_t descriptor = instances ? pointers + LEAVES * 16 : tail;
   const uint32_t size = descriptor + 184;
   const uint32_t bytes = size + LIBAGX_M5_AS_METADATA_BYTES + 64;

   ctx->used = 0;
   uint64_t image_gpu, job_gpu, bounds_gpu, status_gpu;
   uint32_t *image = alloc_arena(ctx, bytes, 1024, &image_gpu);
   struct hk_agx3_envelope_job *job = alloc_arena(ctx, sizeof(*job), 64, &job_gpu);
   struct vk_ir_node *bounds = alloc_arena(ctx, sizeof(*bounds), 64, &bounds_gpu);
   uint32_t *status = alloc_arena(ctx, 64, 64, &status_gpu);
   uint32_t want[512];
   assert(bytes <= sizeof(want));
   memset(image, 0xee, bytes);
   memset(want, 0xee, sizeof(want));
   *status = NONE;
   bounds->aabb = (struct vk_aabb){{-1, 2, 3}, {1, 4, 5}};
   const uint32_t opaque_build_word = 0x12345678;
   *job = (struct hk_agx3_envelope_job){
      .bounds = bounds_gpu, .output_bvh = image_gpu, .end_slot = END_SLOT,
      .primitive_count = PRIMITIVES, .node_count = NODES, .depth = DEPTH,
      .opaque_build_word = opaque_build_word, .resource_id = resource_id,
      .geometry_type = type, .leaf_bound = LEAVES,
   };

   uint32_t *h = &want[64 / 4], *d = &want[descriptor / 4];
   const uint32_t image_lo = image_gpu, image_hi = image_gpu >> 32;
   const uint32_t pointer_table = instances ? pointers : tail;
   const uint32_t header[32] = {
      instances ? 0x8300f032 : 0x2300f032, 0x08000000, size, 0,
      0xbf800000, 0x40000000, 0x40400000, /* -1, 2, 3 */
      0x3f800000, 0x40800000, 0x40a00000, /* 1, 4, 5 */
      tail, 0, descriptor, 0, descriptor, 0, pointer_table, 0, tail, 0,
      image_lo, image_hi, tail, 0, 1, 0, 0, 0,
      resource_id ? resource_id : 1, 0,
      instances ? 0x41d00000 : opaque_build_word, 0x01000000,
   };
   const uint32_t inverse = 0x3daaaaab; /* 1 / 12 */
   const uint32_t leaf_type = type == AABBS ? 4 : 2;
   const uint32_t blas[46] = {
      PRIMITIVES, PRIMITIVES, 0, 0, NODES, DEPTH, 1, 0, 1, 0, 0, 0, 0, 0x3f800000,
      0, 0, leaf_type, 1, 0, 0, leaf_type, 10, 0, 0, 0, 0, 0, inverse, 0x01000000,
      0x01000000, 0x101, 0x10000, 0x10000, 0x00ff0001, 0x02000000, 0x01000005,
      0x03000000, 1, 0, 0x3f800000, 0, 0, 0, 0, 0, 0,
   };
   const uint32_t tlas[46] = {
      PRIMITIVES, 0, 0, PRIMITIVES, NODES, DEPTH, 0, PRIMITIVES, 1, 0, 0, 0, 0,
      0x3f800000, 0, 0, 8, 0, 0, 0, 8, 18, 0, 6, 1, 1, 1, inverse, 0x01000000, 0,
      0x100, 0x10000, 0x10000, 0x00ff0001, 0x02000000, 5, 0x03000002, 1, 0,
      0x3f800000, 0, 0, 0, 0, 0, 0,
   };
   memcpy(h, header, sizeof(header));
   memcpy(d, instances ? tlas : blas, sizeof(blas));
   const struct libagx_m5_as_metadata metadata = {4096, 512};
   memcpy(&want[size / 4], &metadata, sizeof(metadata));

   const struct hk_m5_envelope_args push = {
      .jobs = job_gpu, .status = status_gpu, .job_count = 1,
      .retained_offset = metadata.retained_offset,
      .retained_bytes = metadata.retained_bytes,
   };
   begin(ctx, ctx->envelope);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      sizeof(push), &push);
   vkCmdDispatch(ctx->cmd, 1, 1, 1);
   submit(ctx);
   assert(*status == 0);
   for (uint32_t i = 0; i < bytes / 4; ++i) {
      if (image[i] != want[i])
         fprintf(stderr, "envelope word %u: %08x, not %08x\n", i, image[i], want[i]);
      assert(image[i] == want[i]);
   }
}

static float
random_float(uint32_t seed, int scale)
{
   return ldexpf((float)(int32_t)hash(seed) / 0x1p31f, scale);
}

/* Inner nodes over boxes of every size a root exponent can express. Child
 * bounds are the division by the root's step, rounded outwards. */
static void
check_root_bounds(struct context *ctx)
{
   enum { JOBS = 4096 };
   ctx->used = 0;
   uint64_t boxes_gpu, jobs_gpu, nodes_gpu, status_gpu, state_gpu;
   struct vk_ir_node *boxes = alloc_arena(ctx, JOBS * 8 * sizeof(*boxes), 64, &boxes_gpu);
   struct hk_agx3_leaf_job *jobs = alloc_arena(ctx, JOBS * sizeof(*jobs), 64, &jobs_gpu);
   uint64_t *nodes = alloc_arena(ctx, JOBS * 64, 64, &nodes_gpu);
   uint32_t *status = alloc_arena(ctx, JOBS * 4, 64, &status_gpu);
   struct hk_agx3_plan_state *state =
      alloc_arena(ctx, HK_AGX3_M5_PLAN_TAIL_B, 64, &state_gpu);
   memset(nodes, 0xee, JOBS * 64);
   memset(status, 0xff, JOBS * 4);
   /* A build bounds the encoding by its plan's job count. */
   *state = (struct hk_agx3_plan_state){.job_count = JOBS};
   for (uint32_t j = 0; j < JOBS; ++j) {
      const int scale = (int)(j % 200) - 80;
      jobs[j] = (struct hk_agx3_leaf_job){
         .intermediate_bvh = boxes_gpu, .output_bvh = nodes_gpu, .root_slot = j,
         .child_slot = 0x23456 + j, .child_count = 1 + hash(j) % 8,
         .node_kind = HK_AGX3_NODE_INNER,
      };
      for (uint32_t c = 0; c < 8; ++c) {
         struct vk_aabb *box = &boxes[j * 8 + c].aabb;
         float lo[3], hi[3];
         for (unsigned a = 0; a < 3; ++a) {
            const uint32_t seed = (j * 8 + c) * 6 + a;
            lo[a] = random_float(seed, scale);
            hi[a] = lo[a] + fabsf(random_float(seed + 3, scale - (int)(j % 9)));
         }
         memcpy(&box->min, lo, sizeof(lo));
         memcpy(&box->max, hi, sizeof(hi));
         jobs[j].triangle_offsets[c] = (j * 8 + c) * sizeof(*boxes);
      }
   }

   const struct hk_agx3_leaf_args push = {
      .jobs = jobs_gpu, .status = status_gpu, .job_count = JOBS,
      .counts = state_gpu,
   };
   begin(ctx, ctx->node);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      sizeof(push), &push);
   vkCmdDispatch(ctx->cmd, JOBS / HK_AGX3_NODE_JOBS_PER_GROUP, 1, 1);
   submit(ctx);

   for (uint32_t j = 0; j < JOBS; ++j) {
      const uint64_t *root = &nodes[j * 8];
      const uint32_t count = jobs[j].child_count, slot = jobs[j].child_slot;
      assert(status[j] == HK_AGX3_LEAF_SUCCESS);
      const uint32_t exponent[3] = {
         (root[0] >> 8) & 255, (root[4] >> 8) & 255, root[4] & 255,
      };
      float base[3], step[3];
      for (unsigned a = 0; a < 3; ++a) {
         const uint32_t bits = (uint32_t)(root[a + 1] & 0xffff) << 16;
         memcpy(&base[a], &bits, sizeof(bits));
         assert(exponent[a] >= 1 && exponent[a] <= 249);
         step[a] = ldexpf(1.0f, (int)exponent[a] - 127);
      }
      for (uint32_t t = 0; t < 8; ++t) {
         uint32_t word = t == 0   ? 0xa0 | exponent[0] << 8
                         : t <= 3 ? root[t] & 0xffff
                         : t == 4 ? exponent[1] << 8 | exponent[2]
                         : t == 5 ? slot >> 16
                         : t == 6 ? slot & 0xffff
                                  : 0x1f00 | (count == 8 ? 0 : count);
         uint32_t high = 0;
         if (t < count) {
            const struct vk_aabb *box = &boxes[j * 8 + t].aabb;
            const float lo[3] = {box->min.x, box->min.y, box->min.z};
            const float hi[3] = {box->max.x, box->max.y, box->max.z};
            uint32_t qlo[3], qhi[3];
            for (unsigned a = 0; a < 3; ++a) {
               qlo[a] = floorf((lo[a] - base[a]) / step[a]);
               qhi[a] = ceilf((hi[a] - base[a]) / step[a]);
               while (qlo[a] && base[a] + qlo[a] * step[a] > lo[a])
                  --qlo[a];
               while (qhi[a] < 127 && base[a] + qhi[a] * step[a] < hi[a])
                  ++qhi[a];
               assert(qlo[a] <= qhi[a] && qhi[a] <= 127);
               assert(base[a] + qlo[a] * step[a] <= lo[a]);
               assert(base[a] + qhi[a] * step[a] >= hi[a]);
            }
            word |= HK_AGX3_M5_ROOT_BOUNDS_LO(qhi);
            high = HK_AGX3_M5_ROOT_BOUNDS_HI(qlo, qhi);
         }
         assert(root[t] == (word | (uint64_t)high << 32));
      }
   }
}

int
main(void)
{
   struct context ctx = {0};
   if (!init(&ctx)) {
      printf("Skipping AGX3C build test: no Vulkan CPU device with the "
             "required features\n");
      return 77;
   }

   const VkGeometryTypeKHR types[] = {TRIANGLES, AABBS, INSTANCES};
   const uint32_t sizes[] = {1, 2, 8, 9, 10, 33, 100, 384, 385, 700};
   for (unsigned g = 0; g < 3; ++g)
      for (unsigned s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s)
         for (enum shape shape = BALANCED; shape <= SKEWED; ++shape) {
            check_tree(&ctx, types[g], shape, OPAQUE, sizes[s], sizes[s]);
            /* Inactive leaves, down to a single active one. */
            check_tree(&ctx, types[g], shape, OPAQUE, sizes[s], (sizes[s] + 2) / 3);
            for (enum opacity o = UNHINTED; types[g] == TRIANGLES && o <= HINT_WINS; ++o)
               check_tree(&ctx, types[g], shape, o, sizes[s], sizes[s]);
         }
   check_tree(&ctx, TRIANGLES, RANDOM, MIXED, 20000, 20000);
   check_tree(&ctx, TRIANGLES, BALANCED, OPAQUE, 5000, 4500);
   check_tree(&ctx, INSTANCES, RANDOM, OPAQUE, 20000, 19000);
   check_tree(&ctx, INSTANCES, BALANCED, OPAQUE, 4097, 4097);

   check_failures(&ctx, PLAN_PAIRS, 0);
   for (unsigned f = 0; f < 2; ++f) {
      const enum planner planner = f ? PLAN_FUSED : PLAN;
      check_failures(&ctx, planner, 0);
      check_failures(&ctx, planner, UPDATE);
      check_failures(&ctx, planner, FAST_BUILD);
   }

   check_envelope(&ctx, TRIANGLES, 0);
   check_envelope(&ctx, TRIANGLES, 9);
   check_envelope(&ctx, AABBS, 9);
   check_envelope(&ctx, INSTANCES, 9);
   if (ctx.can_encode)
      check_root_bounds(&ctx);
   else
      printf("Skipping node encoding: no subgroup of eight lanes with "
             "clustered and shuffle operations\n");

   printf("hk_agx3c_build: all plans and images match the model\n");
   fini(&ctx);
   return 0;
}
