/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Execute the production shaders of the software BVH format (hk_bvh.h) on a
 * Vulkan CPU device (Lavapipe): encoding, refit from IR leaves, serialization
 * and deserialization of structures with inactive primitives anywhere, and of
 * updateable ones, whose primitives have the first places. Every active leaf
 * must be in the tree, once and complete, and nothing may be written outside of
 * the structure's size. All memory is filled first, so
 * whatever a shader takes from the place of an inactive leaf shows: once with
 * a value that is wrong everywhere, once with zeros, which can pass for a leaf
 * and for the number of its parent.
 *
 * Copies of every kind must also leave alone what is behind the end of their
 * source and destination, neither of which has to be a multiple of 16 bytes.
 *
 * H-PLOC also builds trees over primitives that all have the same box. A ray
 * must reach every one of them with the stack that the traversal has.
 */

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "bvh/hk_build_interface.h"
#include "util/macros.h"
#include "util/u_math.h"

#define VK_OK(expr) do { \
   VkResult status = (expr); \
   if (status != VK_SUCCESS) { \
      fprintf(stderr, "%s failed (%d)\n", #expr, status); \
      abort(); \
   } \
} while (0)

static const uint32_t encode_spv[] = {
#include "bvh/hk_encode.spv.h"
};
static const uint32_t refit_spv[] = {
#include "bvh/hk_bvh_soft_refit_ir.spv.h"
};
static const uint32_t copy_spv[] = {
#include "bvh/hk_bvh_soft_copy.spv.h"
};
static const uint32_t hploc_spv[] = {
#include "bvh/hploc_internal.spv.h"
};
static const uint32_t hploc_shuffle_spv[] = {
#include "bvh/hploc_internal_shuffle.spv.h"
};
static const uint32_t hploc_short_spv[] = {
#include "bvh/hploc_internal_short.spv.h"
};

enum {
   MAX_LEAVES = 200,
   PUSH_BYTES = 128,
   GUARD_BYTES = 256,
   IMAGE_BYTES = 64 * 1024,
   /* Regions of the one buffer. */
   HEADER = 0,
   IDS = 0x1000,
   COUNTERS = 0x2000,
   IR = 0x10000,
   IMAGE = 0x30000,
   BLOB = IMAGE + IMAGE_BYTES,
   COPY = BLOB + IMAGE_BYTES,
   ARENA_BYTES = COPY + IMAGE_BYTES,
};

#define BLAS(i)       (UINT64_C(0x1000000) + (i) * 256)
#define MOVED_BLAS(i) (UINT64_C(0x7000000) + (i) * 256)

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
   VkPipeline encode, refit, copy;
   /* 0 if the device cannot run H-PLOC. */
   uint32_t hploc_lanes;
   uint8_t *map;
   uint64_t address;
   uint8_t fill;
};

static VkPipeline
make_special_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes,
                      const VkSpecializationInfo *special)
{
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes,
      .pCode = spv,
   };
   VkShaderModule module;
   VK_OK(vkCreateShaderModule(ctx->device, &module_info, NULL, &module));
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = module,
         .pName = "main",
         .pSpecializationInfo = special,
      },
      .layout = ctx->layout,
   };
   VkPipeline pipeline;
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info, NULL,
                                  &pipeline));
   vkDestroyShaderModule(ctx->device, module, NULL);
   return pipeline;
}

static VkPipeline
make_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes)
{
   return make_special_pipeline(ctx, spv, bytes, NULL);
}

static bool
select_device(struct context *ctx)
{
   VkPhysicalDevice devices[16];
   uint32_t count = ARRAY_SIZE(devices);
   if (vkEnumeratePhysicalDevices(ctx->instance, &count, devices) < 0)
      return false;

   for (uint32_t i = 0; i < count; ++i) {
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      };
      VkPhysicalDeviceFeatures2 features = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
         .pNext = &f12,
      };
      VkPhysicalDeviceSubgroupProperties subgroup = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &subgroup,
      };
      vkGetPhysicalDeviceProperties2(devices[i], &props);
      if (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU ||
          props.properties.apiVersion < VK_API_VERSION_1_2)
         continue;
      vkGetPhysicalDeviceFeatures2(devices[i], &features);
      if (!features.features.shaderInt16 || !features.features.shaderInt64 ||
          !f12.shaderInt8 || !f12.bufferDeviceAddress || !f12.scalarBlockLayout)
         continue;
      printf("Executing the software BVH shaders on %s\n",
             props.properties.deviceName);
      const VkSubgroupFeatureFlags hploc =
         VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
         VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
         VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
      if (f12.vulkanMemoryModel && f12.vulkanMemoryModelDeviceScope &&
          (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
          (subgroup.supportedOperations & hploc) == hploc)
         ctx->hploc_lanes = subgroup.subgroupSize;
      ctx->physical = devices[i];
      return true;
   }
   return false;
}

static bool
init(struct context *ctx)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&instance_info, NULL, &ctx->instance) != VK_SUCCESS)
      return false;
   if (!select_device(ctx)) {
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   /* Queue family 0 of a CPU device has compute. */
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .shaderInt8 = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
      .scalarBlockLayout = VK_TRUE,
      .vulkanMemoryModel = ctx->hploc_lanes != 0,
      .vulkanMemoryModelDeviceScope = ctx->hploc_lanes != 0,
   };
   const VkPhysicalDeviceFeatures features = {
      .shaderInt16 = VK_TRUE,
      .shaderInt64 = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .pEnabledFeatures = &features,
   };
   VK_OK(vkCreateDevice(ctx->physical, &device_info, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, 0, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pool_info, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &cmd_info, &ctx->cmd));

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = ARENA_BYTES,
      .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &buffer_info, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   VkPhysicalDeviceMemoryProperties mem;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mem);
   const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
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
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = req.size,
      .memoryTypeIndex = type,
   };
   VK_OK(vkAllocateMemory(ctx->device, &memory_info, NULL, &ctx->memory));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->memory, 0));
   VK_OK(vkMapMemory(ctx->device, ctx->memory, 0, VK_WHOLE_SIZE, 0,
                     (void **)&ctx->map));
   const VkBufferDeviceAddressInfo address_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &address_info);

   const VkPushConstantRange push = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = PUSH_BYTES,
   };
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &layout_info, NULL, &ctx->layout));
   ctx->encode = make_pipeline(ctx, encode_spv, sizeof(encode_spv));
   ctx->refit = make_pipeline(ctx, refit_spv, sizeof(refit_spv));
   ctx->copy = make_pipeline(ctx, copy_spv, sizeof(copy_spv));
   return true;
}

static void
fini(struct context *ctx)
{
   vkDestroyPipeline(ctx->device, ctx->encode, NULL);
   vkDestroyPipeline(ctx->device, ctx->refit, NULL);
   vkDestroyPipeline(ctx->device, ctx->copy, NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

static void
run_groups(struct context *ctx, VkPipeline pipeline, const void *args,
           uint32_t bytes, uint32_t groups)
{
   assert(bytes <= PUSH_BYTES);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &begin));
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      bytes, args);
   vkCmdDispatch(ctx->cmd, groups, 1, 1);
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &submit, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

/* All shaders of the software format have workgroups of 64. */
static void
run(struct context *ctx, VkPipeline pipeline, const void *args, uint32_t bytes,
    uint32_t invocations)
{
   run_groups(ctx, pipeline, args, bytes, DIV_ROUND_UP(invocations, 64));
}

struct build {
   VkGeometryTypeKHR type;
   bool update;
   uint32_t leaves;
   bool active[MAX_LEAVES];
   uint32_t active_count;
   uint32_t ir_stride, out_stride, node_type;
   uint32_t internal_bound, parent_table_offset, size;
};

/* As the driver computes the size, see hk_as_size(). */
static uint32_t
as_size(const struct build *b, uint32_t leaves, uint32_t *parent_table_offset)
{
   const uint32_t internal = MAX2(leaves, 2) - 1;
   const uint32_t size =
      sizeof(struct hk_bvh_header) +
      ALIGN_POT(internal * sizeof(struct hk_bvh_box_node) + leaves * b->out_stride,
                HK_BVH_NODE_PREFETCH_SIZE);
   *parent_table_offset = b->update ? size : 0;
   return size + (b->update ? (internal + leaves) * sizeof(uint32_t) : 0);
}

static vk_aabb
leaf_box(uint32_t i, float shift)
{
   return (vk_aabb){
      .min = {2.0f * i + shift, shift, -1.0f},
      .max = {2.0f * i + shift + 1.0f, shift + 1.0f, 1.0f},
   };
}

/* The leaf pass writes the leaf of primitive i at its place. */
static void
write_leaf(struct context *ctx, const struct build *b, uint32_t place,
           uint32_t i, vk_aabb box)
{
   uint8_t *leaf = ctx->map + IR + place * b->ir_stride;
   ((uint32_t *)(ctx->map + IDS))[place] =
      (place * b->ir_stride) | b->node_type;
   if (b->type == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
      *(struct vk_ir_triangle_node *)leaf = (struct vk_ir_triangle_node){
         .base.aabb = box,
         .coords = {{box.min.x, box.min.y, box.min.z},
                    {box.max.x, box.min.y, box.max.z},
                    {box.min.x, box.max.y, box.min.z}},
         .triangle_id = i,
         .geometry_id_and_flags = 7,
      };
   } else if (b->type == VK_GEOMETRY_TYPE_AABBS_KHR) {
      *(struct vk_ir_aabb_node *)leaf = (struct vk_ir_aabb_node){
         .base.aabb = box,
         .primitive_id = i,
         .geometry_id_and_flags = 7,
      };
   } else {
      *(struct vk_ir_instance_node *)leaf = (struct vk_ir_instance_node){
         .base.aabb = box,
         .base_ptr = BLAS(i),
         .custom_instance_and_mask = 0xff000000u | i,
         .otw_matrix.values = {{1, 0, 0, 2.0f * i}, {0, 1, 0, 0}, {0, 0, 1, 0}},
         .instance_id = i,
      };
   }
}

/* Nothing is written for an inactive primitive but its id. */
static void
write_leaves(struct context *ctx, const struct build *b, float shift)
{
   for (uint32_t i = 0; i < b->leaves; ++i) {
      if (b->active[i])
         write_leaf(ctx, b, i, i, leaf_box(i, shift));
      else
         ((uint32_t *)(ctx->map + IDS))[i] = VK_BVH_INVALID_NODE;
   }
}

static vk_aabb
merge(vk_aabb a, vk_aabb b)
{
   return (vk_aabb){
      .min = {MIN2(a.min.x, b.min.x), MIN2(a.min.y, b.min.y), MIN2(a.min.z, b.min.z)},
      .max = {MAX2(a.max.x, b.max.x), MAX2(a.max.y, b.max.y), MAX2(a.max.z, b.max.z)},
   };
}

/* Internal nodes over the active leaves in random order, children first and
 * the root last, as every builder leaves them. Returns their number. */
static uint32_t
write_tree(struct context *ctx, const struct build *b)
{
   const uint32_t root_offset = b->leaves * b->ir_stride;
   uint32_t open[MAX_LEAVES], count = 0, nodes = 0;
   for (uint32_t i = 0; i < b->leaves; ++i) {
      if (b->active[i])
         open[count++] = (i * b->ir_stride) | b->node_type;
   }
   do {
      uint32_t children[2] = {VK_BVH_INVALID_NODE, VK_BVH_INVALID_NODE};
      vk_aabb box = {0};
      for (unsigned c = 0; c < 2 && count; ++c) {
         const uint32_t pick = rand() % count;
         children[c] = open[pick];
         open[pick] = open[--count];
         const vk_aabb child =
            ((struct vk_ir_node *)(ctx->map + IR + (children[c] & ~3u)))->aabb;
         box = c ? merge(box, child) : child;
      }
      const uint32_t offset =
         root_offset + nodes++ * sizeof(struct vk_ir_box_node);
      *(struct vk_ir_box_node *)(ctx->map + IR + offset) = (struct vk_ir_box_node){
         .base.aabb = box,
         .children = {children[0], children[1]},
      };
      open[count++] = offset | vk_ir_node_internal;
   } while (count > 1);
   return nodes;
}

static void
check_box(vk_aabb outer, vk_aabb box)
{
   const float *a = (const float *)&outer, *b = (const float *)&box;
   for (unsigned i = 0; i < 6; ++i)
      assert(fabsf(a[i] - b[i]) < 1e-2f && (i < 3 ? a[i] <= b[i] : a[i] >= b[i]));
}

/* Walks the structure at image and checks everything a ray can reach. */
static vk_aabb
check_node(const struct build *b, const uint8_t *image, uint32_t reference,
           float shift, bool moved, bool *seen)
{
   const struct hk_bvh_header *header = (const void *)image;
   const uint32_t offset = reference & ~3u;
   if ((reference & 3u) != hk_bvh_node_internal) {
      const uint32_t place = (offset - header->leaf_nodes_offset) / b->out_stride;
      assert(offset >= header->leaf_nodes_offset &&
             (offset - header->leaf_nodes_offset) % b->out_stride == 0 &&
             offset + b->out_stride <=
                (b->update ? b->parent_table_offset : b->size));
      uint32_t i;
      if (b->type == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
         const struct hk_bvh_triangle_node *leaf = (const void *)(image + offset);
         assert((reference & 3u) == hk_bvh_node_triangle);
         i = leaf->primitive_id;
         assert(leaf->geometry_id_and_flags == 7 && i < b->leaves &&
                leaf->coords[1][0] == leaf_box(i, shift).max.x);
      } else if (b->type == VK_GEOMETRY_TYPE_AABBS_KHR) {
         const struct hk_bvh_aabb_node *leaf = (const void *)(image + offset);
         assert((reference & 3u) == hk_bvh_node_aabb);
         i = leaf->primitive_id;
         assert(leaf->geometry_id_and_flags == 7 && i < b->leaves &&
                leaf->bounds.max.x == leaf_box(i, shift).max.x);
      } else {
         const struct hk_bvh_instance_node *leaf = (const void *)(image + offset);
         assert((reference & 3u) == hk_bvh_node_instance);
         i = leaf->instance_id;
         assert(i < b->leaves && place < b->active_count);
         assert(leaf->bvh_ptr == (moved ? MOVED_BLAS(i) : BLAS(i)));
         assert(leaf->custom_instance_and_mask == (0xff000000u | i));
         assert(leaf->wto_matrix.values[0][3] == -2.0f * i);
      }
      assert(b->active[i] && !seen[i]);
      seen[i] = true;
      /* An update finds a leaf by its primitive. Without inactive primitives
       * every leaf has the place of its primitive. */
      if (b->type != VK_GEOMETRY_TYPE_INSTANCES_KHR ||
          b->active_count == b->leaves)
         assert(place == i);
      return leaf_box(i, shift);
   }

   const struct hk_bvh_box_node *node = (const void *)(image + offset);
   assert(offset + sizeof(*node) <= header->leaf_nodes_offset);
   vk_aabb box = {0};
   bool any = false;
   for (unsigned c = 0; c < 2; ++c) {
      if (node->children[c] == HK_BVH_INVALID_NODE)
         continue;
      const vk_aabb child =
         check_node(b, image, node->children[c], shift, moved, seen);
      check_box(node->bounds[c], child);
      box = any ? merge(box, child) : child;
      any = true;
   }
   return box;
}

static void
check_structure(const struct context *ctx, const struct build *b,
                const uint8_t *image, float shift, bool moved)
{
   const struct hk_bvh_header *header = (const void *)image;
   bool seen[MAX_LEAVES] = {0};
   const vk_aabb box =
      check_node(b, image, HK_BVH_ROOT_NODE, shift, moved, seen);
   assert(!memcmp(seen, b->active, b->leaves));
   check_box(header->bounds, box);
   assert(header->compacted_size == b->size);
   assert(header->instance_count ==
          (b->type == VK_GEOMETRY_TYPE_INSTANCES_KHR ? b->active_count : 0));
   for (unsigned i = 0; i < GUARD_BYTES; ++i)
      assert(image[b->size + i] == ctx->fill);
}

static void
test_serialization(struct context *ctx, const struct build *b)
{
   const struct hk_bvh_header *header = (const void *)(ctx->map + IMAGE);
   const uint32_t bytes = header->serialization_size;
   assert(bytes == sizeof(struct vk_accel_struct_serialization_header) +
                      8 * header->instance_count + b->size);
   assert(bytes + GUARD_BYTES <= IMAGE_BYTES);

   struct hk_soft_copy_args args = {
      .src = ctx->address + IMAGE,
      .dst = ctx->address + BLOB,
      .mode = HK_SOFT_COPY_SERIALIZE,
   };
   for (args.pass = 0; args.pass < 2; ++args.pass)
      run(ctx, ctx->copy, &args, sizeof(args), b->size / 16);
   for (unsigned i = 0; i < GUARD_BYTES; ++i)
      assert(ctx->map[BLOB + bytes + i] == ctx->fill);

   /* The application moves every bottom-level structure and says so. */
   struct vk_accel_struct_serialization_header *blob =
      (void *)(ctx->map + BLOB);
   assert(blob->instance_count == header->instance_count &&
          blob->deserialization_size == b->size);
   bool seen[MAX_LEAVES] = {0};
   for (uint32_t i = 0; i < blob->instance_count; ++i) {
      const uint64_t index = (blob->instances[i] - BLAS(0)) / 256;
      assert(index < b->leaves && blob->instances[i] == BLAS(index) &&
             b->active[index] && !seen[index]);
      seen[index] = true;
      blob->instances[i] = MOVED_BLAS(index);
   }

   args.src = ctx->address + BLOB;
   args.dst = ctx->address + COPY;
   args.mode = HK_SOFT_COPY_DESERIALIZE;
   for (args.pass = 0; args.pass < 2; ++args.pass)
      run(ctx, ctx->copy, &args, sizeof(args), b->size / 16);
   check_structure(ctx, b, ctx->map + COPY, 0.0f, true);
}

/* Update the structure at image from the leaves at the first places. */
static void
refit(struct context *ctx, const struct build *b, const uint8_t *image,
      uint32_t places)
{
   memset(ctx->map + COUNTERS, 0, (MAX2(places, 2) - 1) * sizeof(uint32_t));
   const struct hk_soft_refit_ir_args args = {
      .intermediate_bvh = ctx->address + IR,
      .output_bvh = ctx->address + (image - ctx->map),
      .counters = ctx->address + COUNTERS,
      .ids = ctx->address + IDS,
      .geometry_type = b->type,
      .leaf_node_bound = places,
   };
   run(ctx, ctx->refit, &args, sizeof(args), places);
}

static void
test_build(struct context *ctx, struct build *b, uint8_t fill)
{
   ctx->fill = fill;
   switch (b->type) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
      b->ir_stride = sizeof(struct vk_ir_triangle_node);
      b->out_stride = sizeof(struct hk_bvh_triangle_node);
      b->node_type = vk_ir_node_triangle;
      break;
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      b->ir_stride = sizeof(struct vk_ir_aabb_node);
      b->out_stride = sizeof(struct hk_bvh_aabb_node);
      b->node_type = vk_ir_node_aabb;
      break;
   default:
      b->ir_stride = sizeof(struct vk_ir_instance_node);
      b->out_stride = sizeof(struct hk_bvh_instance_node);
      b->node_type = vk_ir_node_instance;
      break;
   }
   b->active_count = 0;
   for (uint32_t i = 0; i < b->leaves; ++i)
      b->active_count += b->active[i];
   b->internal_bound = MAX2(b->leaves, 2) - 1;
   uint32_t parent_table_bound;
   const uint32_t size_bound = as_size(b, b->leaves, &parent_table_bound);
   assert(size_bound + GUARD_BYTES <= IMAGE_BYTES);
   /* An updateable structure is laid out for the primitives it has. */
   b->size = as_size(b, b->update ? b->active_count : b->leaves,
                     &b->parent_table_offset);

   memset(ctx->map, ctx->fill, ARENA_BYTES);
   write_leaves(ctx, b, 0.0f);
   struct vk_ir_header *ir_header = (void *)(ctx->map + HEADER);
   *ir_header = (struct vk_ir_header){
      .active_leaf_count = b->active_count,
      .ir_internal_node_count = write_tree(ctx, b),
   };
   const struct hk_encode_args encode = {
      .intermediate_bvh = ctx->address + IR,
      .output_bvh = ctx->address + IMAGE,
      .header = ctx->address + HEADER,
      .root_offset = b->leaves * b->ir_stride,
      .internal_node_bound = b->internal_bound,
      .leaf_node_bound = b->leaves,
      .geometry_type = b->type,
      .as_size = size_bound,
      .parent_table_offset = parent_table_bound,
   };
   run(ctx, ctx->encode, &encode, sizeof(encode), b->internal_bound + b->leaves);
   check_structure(ctx, b, ctx->map + IMAGE, 0.0f, false);

   if (b->type == VK_GEOMETRY_TYPE_INSTANCES_KHR)
      test_serialization(ctx, b);

   if (b->update) {
      const float shift = 0.5f;
      memset(ctx->map + IR, ctx->fill, IMAGE - IR);
      write_leaves(ctx, b, shift);
      refit(ctx, b, ctx->map + IMAGE, b->leaves);
      if (b->active_count)
         check_structure(ctx, b, ctx->map + IMAGE, shift, false);
   }
}

enum { SOURCE_GUARD = 0xa5, COPY_GUARD = 0x5a };

/* Fills a region and returns where to put this many bytes in it: at its start,
 * or with a page size, right before a page that nothing can access. */
static uint8_t *
place_before_guard(struct context *ctx, uint32_t region, uint32_t bytes,
                   uint8_t guard, size_t page)
{
   uint8_t *start = ctx->map + region;
   memset(start, guard, IMAGE_BYTES);
   if (!page)
      return start;
   uint8_t *end =
      (uint8_t *)ALIGN_POT((uintptr_t)start + IMAGE_BYTES / 4, page);
   assert(bytes <= IMAGE_BYTES / 4 && end + page <= start + IMAGE_BYTES);
   assert(!mprotect(end, page, PROT_NONE));
   return end - bytes;
}

static void
check_guard(uint8_t *end, uint8_t guard, size_t page)
{
   if (page)
      assert(!mprotect(end, page, PROT_READ | PROT_WRITE));
   for (unsigned i = 0; i < GUARD_BYTES; ++i)
      assert(end[i] == guard);
}

/* Copies like the driver, and updates the copy if asked to. What follows the
 * source differs from what follows the destination, so a copy of it shows.
 * With a page size, reading it is an error too. Returns the destination. */
static const uint8_t *
copy_exactly(struct context *ctx, const struct build *b, uint32_t mode,
             const uint8_t *data, uint32_t src_bytes, uint32_t dst_bytes,
             bool update, size_t page)
{
   uint8_t *src =
      place_before_guard(ctx, BLOB, src_bytes, SOURCE_GUARD, page);
   uint8_t *dst = place_before_guard(ctx, COPY, dst_bytes, COPY_GUARD, page);
   memcpy(src, data, src_bytes);

   struct hk_soft_copy_args args = {
      .src = ctx->address + (src - ctx->map),
      .dst = ctx->address + (dst - ctx->map),
      .mode = mode,
   };
   /* The driver limits the threads too, so that each copies several blocks of
    * a large structure. One workgroup gets there with less memory. */
   const uint32_t threads = MIN2(DIV_ROUND_UP(b->size, 16), 64);
   const uint32_t passes = mode == HK_SOFT_COPY_CLONE ? 1 : 2;
   for (args.pass = 0; args.pass < passes; ++args.pass)
      run(ctx, ctx->copy, &args, sizeof(args), threads);
   if (update)
      refit(ctx, b, dst, b->leaves);

   check_guard(src + src_bytes, SOURCE_GUARD, page);
   check_guard(dst + dst_bytes, COPY_GUARD, page);
   assert(!memcmp(src, data, src_bytes));
   return dst;
}

/* An application only has to provide the size it got from the query, and its
 * own data or the end of the buffer can follow right behind it. */
static void
test_exact_copies(struct context *ctx, struct build *b, size_t page)
{
   memset(b->active, true, b->leaves);
   test_build(ctx, b, 0xcd);
   const uint8_t *image = ctx->map + IMAGE;

   /* A compacting copy is the same as a clone. */
   const uint8_t *copy = copy_exactly(ctx, b, HK_SOFT_COPY_CLONE, image,
                                      b->size, b->size, false, page);
   assert(!memcmp(copy, image, b->size));

   static uint8_t blob[IMAGE_BYTES / 4];
   const struct hk_bvh_header *header = (const void *)image;
   const uint32_t bytes = header->serialization_size;
   assert(bytes <= sizeof(blob));
   copy = copy_exactly(ctx, b, HK_SOFT_COPY_SERIALIZE, image, b->size, bytes,
                       false, page);
   assert(!memcmp(copy + bytes - b->size, image, b->size));
   memcpy(blob, copy, bytes);
   copy = copy_exactly(ctx, b, HK_SOFT_COPY_DESERIALIZE, blob, bytes, b->size,
                       false, page);
   assert(!memcmp(copy, image, b->size));

   if (b->update) {
      const float shift = 0.25f;
      write_leaves(ctx, b, shift);
      copy = copy_exactly(ctx, b, HK_SOFT_COPY_CLONE, image, b->size, b->size,
                          true, page);
      ctx->fill = COPY_GUARD;
      if (b->leaves && !page)
         check_structure(ctx, b, copy, shift, false);
   }
}

/* Only the number of primitives of an update has to be that of the build: the
 * most they could have been can differ, and a destination has room for that of
 * the update. The build here has `spare` places without a primitive, updates
 * have `update_spare`, and the last of those hold leaves that no update should
 * have. Nothing may be written past what the destination has room for, no such
 * leaf may widen a box, and the updates must be complete. */
static void
test_other_counts(struct context *ctx, VkGeometryTypeKHR type, uint32_t count,
                  uint32_t spare, uint32_t update_spare, uint8_t fill)
{
   struct build b = {.type = type, .update = true, .leaves = count + spare};
   memset(b.active, true, count);
   test_build(ctx, &b, fill);

   /* What hk_cmd_refit_soft() copies for an update into another structure. */
   const uint32_t places = count + update_spare;
   uint32_t unused;
   const uint32_t room = as_size(&b, places, &unused);
   assert(b.size <= room && room + GUARD_BYTES <= IMAGE_BYTES);
   const struct hk_soft_copy_args copy = {
      .src = ctx->address + IMAGE,
      .dst = ctx->address + COPY,
      .mode = HK_SOFT_COPY_CLONE,
   };
   run(ctx, ctx->copy, &copy, sizeof(copy), DIV_ROUND_UP(room, 16));
   check_structure(ctx, &b, ctx->map + COPY, 0.5f, false);

   static const uint32_t images[] = {IMAGE, COPY};
   for (unsigned i = 0; i < 2; ++i) {
      const float shift = 0.25f * i;
      memset(ctx->map + IR, ctx->fill, IMAGE - IR);
      memset(ctx->map + IDS, 0xff, places * sizeof(uint32_t));
      for (uint32_t place = 0; place < places; ++place) {
         if (place < count)
            write_leaf(ctx, &b, place, place, leaf_box(place, shift));
         else if (place >= count + update_spare / 2)
            write_leaf(ctx, &b, place, place, leaf_box(place, 1e6f));
      }
      refit(ctx, &b, ctx->map + images[i], places);
      check_structure(ctx, &b, ctx->map + images[i], shift, false);
   }
}

/* Visits the structure at image like hk_build_ray_traversal() does for a ray
 * that hits every box at the same distance: the first child next, the second
 * one from the stack later, or never if the stack is full. Returns how many
 * entries of the stack it used. */
static uint32_t
visit_all(const uint8_t *image, uint32_t leaves, bool *seen)
{
   const struct hk_bvh_header *header = (const void *)image;
   uint32_t stack[HK_MAX_TLAS_DEPTH + HK_MAX_BLAS_DEPTH];
   uint32_t used = 0, most = 0, reference = HK_BVH_ROOT_NODE;
   while (true) {
      const uint8_t *node = image + (reference & ~3u);
      if ((reference & 3u) == hk_bvh_node_internal) {
         assert(node + sizeof(struct hk_bvh_box_node) <=
                image + header->leaf_nodes_offset);
         const uint32_t *children = ((const struct hk_bvh_box_node *)node)->children;
         assert(children[0] != HK_BVH_INVALID_NODE &&
                children[1] != HK_BVH_INVALID_NODE);
         if (used < ARRAY_SIZE(stack))
            stack[used++] = children[1];
         most = MAX2(most, used);
         reference = children[0];
         continue;
      }
      assert((reference & 3u) == hk_bvh_node_aabb);
      const uint32_t i = ((const struct hk_bvh_aabb_node *)node)->primitive_id;
      assert(i < leaves && !seen[i]);
      seen[i] = true;
      if (!used)
         return most;
      reference = stack[--used];
   }
}

/* All primitives have the same box, so all merges cost the same. Each step has
 * to merge as many pairs as it can. With one pair per step the tree is a chain
 * instead, and with the 32 lanes of a GPU 150 primitives are already too many
 * for the stack. The CPU has fewer lanes and shorter chains, so check for the
 * depth of a balanced tree. */
static void
test_same_box(struct context *ctx, VkPipeline hploc, uint32_t leaves)
{
   const uint32_t internal = leaves - 1;
   const uint32_t root_offset = leaves * sizeof(struct vk_ir_aabb_node);
   const uint32_t size = sizeof(struct hk_bvh_header) +
                         internal * sizeof(struct hk_bvh_box_node) +
                         leaves * sizeof(struct hk_bvh_aabb_node);
   assert(size <= IMAGE_BYTES);
   assert(root_offset + internal * sizeof(struct vk_ir_box_node) <= IMAGE - IR);
   assert(leaves * sizeof(struct key32_id_pair) <= COUNTERS - IDS);

   memset(ctx->map, 0xcd, IMAGE + size);
   struct vk_ir_aabb_node *ir = (void *)(ctx->map + IR);
   struct key32_id_pair *ids = (void *)(ctx->map + IDS);
   for (uint32_t i = 0; i < leaves; ++i) {
      ir[i] = (struct vk_ir_aabb_node){
         .base.aabb = leaf_box(0, 0.0f),
         .primitive_id = i,
      };
      ids[i] = (struct key32_id_pair){
         .id = (i * sizeof(*ir)) | vk_ir_node_aabb,
      };
   }
   struct vk_ir_header *ir_header = (void *)(ctx->map + HEADER);
   *ir_header = (struct vk_ir_header){.active_leaf_count = leaves};
   memset(ctx->map + COUNTERS, 0xff, internal * sizeof(uint32_t));
   const struct hploc_args build = {
      .header = ctx->address + HEADER,
      .bvh = ctx->address + IR,
      .ids = ctx->address + IDS,
      .ranges = ctx->address + COUNTERS,
      .internal_node_base = root_offset,
      .ir_leaf_stride = sizeof(*ir),
      .ir_leaf_type = vk_ir_node_aabb,
   };
   run_groups(ctx, hploc, &build, sizeof(build),
              DIV_ROUND_UP(leaves, ctx->hploc_lanes));
   assert(ir_header->ir_internal_node_count == internal);

   const struct hk_encode_args encode = {
      .intermediate_bvh = ctx->address + IR,
      .output_bvh = ctx->address + IMAGE,
      .header = ctx->address + HEADER,
      .root_offset = root_offset,
      .internal_node_bound = internal,
      .leaf_node_bound = leaves,
      .geometry_type = VK_GEOMETRY_TYPE_AABBS_KHR,
      .as_size = size,
   };
   run(ctx, ctx->encode, &encode, sizeof(encode), internal + leaves);

   bool seen[MAX_LEAVES] = {0};
   const uint32_t used = visit_all(ctx->map + IMAGE, leaves, seen);
   for (uint32_t i = 0; i < leaves; ++i)
      assert(seen[i]);
   if (used > util_logbase2_ceil(leaves)) {
      fprintf(stderr, "%u primitives with the same box take %u stack entries\n",
              leaves, used);
      abort();
   }
}

static void
test_same_boxes(struct context *ctx)
{
   static const struct {
      const uint32_t *spv;
      size_t bytes;
   } searches[] = {
      {hploc_spv, sizeof(hploc_spv)},
      {hploc_shuffle_spv, sizeof(hploc_shuffle_spv)},
      {hploc_short_spv, sizeof(hploc_short_spv)},
   };
   const VkSpecializationMapEntry entry = {
      .constantID = SUBGROUP_SIZE_ID,
      .size = sizeof(ctx->hploc_lanes),
   };
   const VkSpecializationInfo special = {
      .mapEntryCount = 1,
      .pMapEntries = &entry,
      .dataSize = sizeof(ctx->hploc_lanes),
      .pData = &ctx->hploc_lanes,
   };
   for (unsigned s = 0; s < ARRAY_SIZE(searches); ++s) {
      VkPipeline hploc = make_special_pipeline(ctx, searches[s].spv,
                                               searches[s].bytes, &special);
      for (uint32_t leaves = 2; leaves <= MAX_LEAVES; ++leaves)
         test_same_box(ctx, hploc, leaves);
      vkDestroyPipeline(ctx->device, hploc, NULL);
   }
   printf("H-PLOC with %u lanes: balanced trees over equal boxes\n",
          ctx->hploc_lanes);
}

int
main(void)
{
   struct context ctx = {0};
   if (!init(&ctx)) {
      printf("Skipping: no Vulkan CPU device with the required features\n");
      return 77;
   }

   static const struct {
      VkGeometryTypeKHR type;
      bool update;
   } kinds[] = {
      {VK_GEOMETRY_TYPE_TRIANGLES_KHR, false},
      {VK_GEOMETRY_TYPE_TRIANGLES_KHR, true},
      {VK_GEOMETRY_TYPE_AABBS_KHR, false},
      {VK_GEOMETRY_TYPE_AABBS_KHR, true},
      {VK_GEOMETRY_TYPE_INSTANCES_KHR, false},
   };
   const size_t page = sysconf(_SC_PAGESIZE);
   unsigned builds = 0, tails = 0;
   for (unsigned k = 0; k < ARRAY_SIZE(kinds); ++k) {
      struct build b = {.type = kinds[k].type, .update = kinds[k].update};
      /* Every pattern of up to six primitives, then larger builds in which
       * from none to nearly all are inactive. */
      for (b.leaves = 0; b.leaves <= 6; ++b.leaves) {
         for (uint32_t pattern = 0; pattern < 1u << b.leaves; ++pattern) {
            /* The primitives of an updateable structure have the first places. */
            if (b.update && (pattern & (pattern + 1)))
               continue;
            for (uint32_t i = 0; i < b.leaves; ++i)
               b.active[i] = pattern >> i & 1;
            test_build(&ctx, &b, 0xcd);
            test_build(&ctx, &b, 0);
            builds += 2;
         }
      }
      for (unsigned round = 0; round < 40; ++round) {
         b.leaves = round < 4 ? MAX_LEAVES : 7 + rand() % (MAX_LEAVES - 6);
         const uint32_t count = b.leaves * (8 - round % 8) / 8;
         for (uint32_t i = 0; i < b.leaves; ++i)
            b.active[i] = b.update ? i < count : rand() % 8 >= round % 8;
         test_build(&ctx, &b, 0xcd);
         test_build(&ctx, &b, 0);
         builds += 2;
      }
      static const uint32_t copied[] = {0, 1, 2, 3, 4, 5, 6, 59, 60};
      for (unsigned i = 0; i < ARRAY_SIZE(copied); ++i) {
         b.leaves = copied[i];
         test_exact_copies(&ctx, &b, 0);
         ++builds;
         /* Larger pages do not fit into the regions. */
         if (page <= IMAGE_BYTES / 4) {
            test_exact_copies(&ctx, &b, page);
            ++builds;
         }
         tails |= 1u << (b.size % 16);
      }
   }
   /* The copies ended at every word of a block. */
   assert(tails == (1u << 0 | 1u << 4 | 1u << 8 | 1u << 12));
   static const uint32_t counts[] = {1, 2, 15, 60}, spares[] = {0, 1, 40};
   for (unsigned i = 0; i < 4 * 3 * 3 * 4; ++i) {
      test_other_counts(&ctx,
                        i & 1 ? VK_GEOMETRY_TYPE_AABBS_KHR
                              : VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                        counts[i / 4 % 4], spares[i / 16 % 3], spares[i / 48],
                        i & 2 ? 0 : 0xcd);
      ++builds;
   }
   printf("hk_soft_bvh: %u builds right\n", builds);
   if (ctx.hploc_lanes)
      test_same_boxes(&ctx);
   else
      printf("Skipping H-PLOC: the device lacks subgroup operations\n");
   fini(&ctx);
   return 0;
}
