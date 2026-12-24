/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * aurora-descriptor-interleave: vkd3d-proton's interleaved resource heap, in
 * the memory layout it takes from the descriptor buffer properties
 * (check_embedded() in hk_vulkan_descriptor_buffer_sizes.c).
 *
 * The heap is one array of mutable descriptors in a descriptor buffer. A buffer
 * view fills one element twice: its texel buffer descriptor (or that of its
 * counter) at the start, and its storage or uniform buffer descriptor at a
 * fixed offset. Set 0 reaches the former and the images, set 1 is the same
 * memory bound at that offset. A shader (aurora_descriptor_interleave.comp)
 * reads and writes each kind of resource through both, with uniform and with
 * non-uniform indices, and every value and written buffer is compared.
 *
 * Each case runs with the heap at a multiple of 256 bytes and again one set
 * offset alignment past it, so that image and texel buffer stores also take
 * their descriptors from the least aligned set address the driver allows.
 *
 * usage: aurora-descriptor-interleave [--shim]
 * With --shim nothing executes, and only recording and submission are tested.
 */
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "aurora_descriptor_interleave_shaders.h"

#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))
#define GROUPS       2u
#define GROUP_SIZE   8u
#define ELEMENTS     (GROUPS * GROUP_SIZE)
#define TEXELS       64u
#define REGION       256u /* bytes of each group in a buffer: 64 words */

enum element { SRV, UAV, CBV, IMAGE_UAV, IMAGE_SRV, COUNTER };

/* All of the data in one host-visible buffer, a slot of GROUPS regions each */
enum slot {
   SLOT_SRC,       /* typed and raw source */
   SLOT_CBV,
   SLOT_TEXELS,    /* copied to the sampled images */
   SLOT_DST,       /* typed and raw destination */
   SLOT_IMAGE,     /* copied from the storage images */
   SLOT_COUNTER,
   SLOT_COUNTED,   /* the buffer with the counter */
   SLOT_COUNT,
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkPhysicalDeviceMemoryProperties mem_props;

static void
die(const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   fputs("FATAL ", stdout);
   vprintf(fmt, ap);
   fputc('\n', stdout);
   va_end(ap);
   exit(2);
}

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS)                                                    \
         die("%s:%d %s = %d", __FILE__, __LINE__, #call, (int)r_);             \
   } while (0)

static VkDeviceSize
max2(VkDeviceSize a, VkDeviceSize b)
{
   return a > b ? a : b;
}

static uint32_t
memory_type(uint32_t bits, VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i)
      if ((bits & (1u << i)) &&
          (mem_props.memoryTypes[i].propertyFlags & want) == want)
         return i;
   die("no memory type with 0x%x of 0x%x", want, bits);
   return 0;
}

struct buffer {
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkDeviceAddress address;
   uint8_t *map;
};

static struct buffer
make_buffer(VkDeviceSize size, VkBufferUsageFlags usage)
{
   struct buffer b;
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   CHECK(vkCreateBuffer(dev, &info, NULL, &b.buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, b.buffer, &req);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = req.size,
      .memoryTypeIndex = memory_type(req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   };
   CHECK(vkAllocateMemory(dev, &alloc, NULL, &b.memory));
   CHECK(vkBindBufferMemory(dev, b.buffer, b.memory, 0));
   CHECK(vkMapMemory(dev, b.memory, 0, VK_WHOLE_SIZE, 0, (void **)&b.map));
   const VkBufferDeviceAddressInfo address = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = b.buffer,
   };
   b.address = vkGetBufferDeviceAddress(dev, &address);
   return b;
}

static void
free_buffer(struct buffer *b)
{
   vkDestroyBuffer(dev, b->buffer, NULL);
   vkFreeMemory(dev, b->memory, NULL);
}

struct image {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

/* An 8x8 R32_UINT image */
static struct image
make_image(VkImageUsageFlags usage)
{
   struct image i;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32_UINT,
      .extent = {8, 8, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
   };
   CHECK(vkCreateImage(dev, &info, NULL, &i.image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, i.image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = memory_type(req.memoryTypeBits, 0),
   };
   CHECK(vkAllocateMemory(dev, &alloc, NULL, &i.memory));
   CHECK(vkBindImageMemory(dev, i.image, i.memory, 0));
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = i.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R32_UINT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(vkCreateImageView(dev, &view, NULL, &i.view));
   return i;
}

static void
free_image(struct image *i)
{
   vkDestroyImageView(dev, i->view, NULL);
   vkDestroyImage(dev, i->image, NULL);
   vkFreeMemory(dev, i->memory, NULL);
}

static unsigned failures;

static void
expect(uint32_t got, uint32_t want, const char *what, const char *pass,
       unsigned group, unsigned i)
{
   if (got != want && failures++ < 40)
      printf("FAIL %s: %s, group %u, element %u: 0x%08x, want 0x%08x\n", pass,
             what, group, i, got, want);
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&instance_info, NULL, &instance));
   uint32_t count = 1;
   VkResult r = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0)
      die("no Vulkan device");
   vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);

   VkPhysicalDeviceDescriptorBufferPropertiesEXT db = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT,
   };
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &db,
   };
   vkGetPhysicalDeviceProperties2(pdev, &props);

   /* vkd3d_bindless_embedded_mutable_raw_buffer_offset() */
   const VkDeviceSize align = db.descriptorBufferOffsetAlignment;
   const VkDeviceSize ssbo_size = db.storageBufferDescriptorSize;
   VkDeviceSize texel_size = max2(db.uniformTexelBufferDescriptorSize,
                                  db.storageTexelBufferDescriptorSize);
   const VkDeviceSize element_size =
      max2(max2(db.sampledImageDescriptorSize, db.storageImageDescriptorSize),
           max2(texel_size, max2(ssbo_size, db.uniformBufferDescriptorSize)));
   if (db.sampledImageDescriptorSize > db.storageImageDescriptorSize)
      texel_size = max2(texel_size, db.storageImageDescriptorSize);
   const VkDeviceSize raw_offset = (texel_size + align - 1) / align * align;
   printf("%s: %llu-byte elements, buffers at %llu, sets at %llu\n",
          props.properties.deviceName, (unsigned long long)element_size,
          (unsigned long long)raw_offset, (unsigned long long)align);
   if (align > ssbo_size ||
       raw_offset + max2(ssbo_size, db.uniformBufferDescriptorSize) >
          element_size)
      die("the descriptors of a buffer view do not fit one element");

   VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mutable_features = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT,
      .mutableDescriptorType = VK_TRUE,
   };
   VkPhysicalDeviceDescriptorBufferFeaturesEXT buffer_features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
      .pNext = &mutable_features,
      .descriptorBuffer = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features features12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &buffer_features,
      .bufferDeviceAddress = VK_TRUE,
      .runtimeDescriptorArray = VK_TRUE,
      .shaderUniformTexelBufferArrayDynamicIndexing = VK_TRUE,
      .shaderStorageTexelBufferArrayDynamicIndexing = VK_TRUE,
      .shaderUniformBufferArrayNonUniformIndexing = VK_TRUE,
      .shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
      .shaderStorageBufferArrayNonUniformIndexing = VK_TRUE,
      .shaderStorageImageArrayNonUniformIndexing = VK_TRUE,
      .shaderUniformTexelBufferArrayNonUniformIndexing = VK_TRUE,
      .shaderStorageTexelBufferArrayNonUniformIndexing = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &features12,
      .features = {
         .shaderUniformBufferArrayDynamicIndexing = VK_TRUE,
         .shaderSampledImageArrayDynamicIndexing = VK_TRUE,
         .shaderStorageBufferArrayDynamicIndexing = VK_TRUE,
         .shaderStorageImageArrayDynamicIndexing = VK_TRUE,
      },
   };
   static const char *const extensions[] = {
      VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME,
      VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME,
   };
   /* Family 0 is universal on every driver this runs on. */
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = ARRAY_LEN(extensions),
      .ppEnabledExtensionNames = extensions,
   };
   CHECK(vkCreateDevice(pdev, &device_info, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

#define PROC(name) PFN_##name name = (PFN_##name)vkGetDeviceProcAddr(dev, #name)
   PROC(vkGetDescriptorSetLayoutBindingOffsetEXT);
   PROC(vkGetDescriptorEXT);
   PROC(vkCmdBindDescriptorBuffersEXT);
   PROC(vkCmdSetDescriptorBufferOffsetsEXT);
#undef PROC

   /* The two set layouts of vkd3d_bindless_state_add_binding() */
   static const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };
   const VkMutableDescriptorTypeListEXT lists[] = {
      {0, NULL},
      {ARRAY_LEN(types), types},
   };
   const VkDescriptorSetLayoutBinding typed_bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       (uint32_t)max2(64 / ssbo_size, 2), VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, ELEMENTS, VK_SHADER_STAGE_ALL, NULL},
   };
   const VkDescriptorSetLayoutBinding raw_binding = {
      0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, ELEMENTS, VK_SHADER_STAGE_ALL, NULL};
   VkDescriptorSetLayout set_layouts[2];
   VkDeviceSize results_offset, heap_offset, raw_heap_offset;
   for (unsigned s = 0; s < 2; ++s) {
      const VkMutableDescriptorTypeCreateInfoEXT mutable_info = {
         .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
         .mutableDescriptorTypeListCount = s ? 1 : 2,
         .pMutableDescriptorTypeLists = s ? &lists[1] : lists,
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &mutable_info,
         .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
         .bindingCount = s ? 1 : 2,
         .pBindings = s ? &raw_binding : typed_bindings,
      };
      CHECK(vkCreateDescriptorSetLayout(dev, &info, NULL, &set_layouts[s]));
   }
   vkGetDescriptorSetLayoutBindingOffsetEXT(dev, set_layouts[0], 0,
                                            &results_offset);
   vkGetDescriptorSetLayoutBindingOffsetEXT(dev, set_layouts[0], 1,
                                            &heap_offset);
   vkGetDescriptorSetLayoutBindingOffsetEXT(dev, set_layouts[1], 0,
                                            &raw_heap_offset);

   const VkPushConstantRange push_range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 2,
      .pSetLayouts = set_layouts,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push_range,
   };
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(dev, &layout_info, NULL, &layout));

   VkPipeline pipelines[2];
   for (unsigned divergent = 0; divergent < 2; ++divergent) {
      const VkShaderModuleCreateInfo module_info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = divergent ? sizeof(descriptor_interleave_divergent)
                               : sizeof(descriptor_interleave_uniform),
         .pCode = divergent ? descriptor_interleave_divergent
                            : descriptor_interleave_uniform,
      };
      VkShaderModule module;
      CHECK(vkCreateShaderModule(dev, &module_info, NULL, &module));
      const VkComputePipelineCreateInfo pipeline_info = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = module,
            .pName = "main",
         },
         .layout = layout,
      };
      CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipeline_info,
                                     NULL, &pipelines[divergent]));
      vkDestroyShaderModule(dev, module, NULL);
   }

   const VkBufferUsageFlags data_usage =
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
      VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
   struct buffer data = make_buffer(SLOT_COUNT * GROUPS * REGION, data_usage);
   struct buffer out = make_buffer(GROUPS * TEXELS * 16, data_usage);
   struct buffer heap = make_buffer(
      1024 + ELEMENTS * element_size,
      VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT);
   struct image storage[GROUPS], sampled[GROUPS];
   for (unsigned g = 0; g < GROUPS; ++g) {
      storage[g] = make_image(VK_IMAGE_USAGE_STORAGE_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
      sampled[g] = make_image(VK_IMAGE_USAGE_SAMPLED_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT);
   }

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(dev, &pool_info, NULL, &pool));

   for (unsigned c = 0; c < 4; ++c) {
      const bool divergent = c & 1;
      const VkDeviceSize set_offset = (c & 2) ? align : 0;
      const uint32_t pass = 0x1000u * (c + 1);
      char name[64];
      snprintf(name, sizeof(name), "%s indices, set at 0x%llx",
               divergent ? "divergent" : "uniform",
               (unsigned long long)set_offset);

#define WORDS(slot, g)                                                         \
   ((uint32_t *)(data.map + ((slot) * GROUPS + (g)) * REGION))
#define ADDRESS(slot, g)                                                       \
   (data.address + ((slot) * GROUPS + (g)) * REGION)
      memset(data.map, 0xee, SLOT_COUNT * GROUPS * REGION);
      memset(out.map, 0xee, GROUPS * TEXELS * 16);
      for (unsigned g = 0; g < GROUPS; ++g) {
         for (unsigned i = 0; i < TEXELS; ++i) {
            WORDS(SLOT_SRC, g)[i] = 0x10000000u + (pass << 8) + g * 0x100u + i;
            WORDS(SLOT_CBV, g)[i] = 0x20000000u + (pass << 8) + g * 0x100u + i;
            WORDS(SLOT_TEXELS, g)[i] =
               0x30000000u + (pass << 8) + g * 0x100u + i;
         }
         WORDS(SLOT_COUNTER, g)[0] = 0;
      }

      /* Copy each element from a cached one, as CopyDescriptors() does. */
      memset(heap.map, 0, 1024 + ELEMENTS * element_size);
      uint8_t *const set = heap.map + set_offset;
      const VkDescriptorAddressInfoEXT results = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = out.address,
         .range = GROUPS * TEXELS * 16,
      };
      const VkDescriptorGetInfoEXT get_results = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .data.pStorageBuffer = &results,
      };
      vkGetDescriptorEXT(dev, &get_results, ssbo_size,
                         set + results_offset + ssbo_size);
      for (unsigned g = 0; g < GROUPS; ++g) {
         const struct {
            enum element element;
            VkDescriptorType type;
            VkDeviceAddress address;
         } views[] = {
            {SRV, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ADDRESS(SLOT_SRC, g)},
            {SRV, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
             ADDRESS(SLOT_SRC, g)},
            {UAV, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ADDRESS(SLOT_DST, g)},
            {UAV, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
             ADDRESS(SLOT_DST, g)},
            {CBV, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, ADDRESS(SLOT_CBV, g)},
            {COUNTER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             ADDRESS(SLOT_COUNTED, g)},
            {COUNTER, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
             ADDRESS(SLOT_COUNTER, g)},
         };
         uint8_t elements[GROUP_SIZE][256];
         if (element_size > sizeof(elements[0]))
            die("%llu-byte elements", (unsigned long long)element_size);
         memset(elements, 0, sizeof(elements));
         for (unsigned v = 0; v < ARRAY_LEN(views); ++v) {
            const bool texel =
               views[v].type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
               views[v].type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
            const VkDescriptorAddressInfoEXT info = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
               .address = views[v].address,
               .range = REGION,
               .format = texel ? VK_FORMAT_R32_UINT : VK_FORMAT_UNDEFINED,
            };
            const VkDescriptorGetInfoEXT get = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
               .type = views[v].type,
               .data.pStorageBuffer = &info,
            };
            const size_t size =
               views[v].type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                  ? db.uniformTexelBufferDescriptorSize
               : texel ? db.storageTexelBufferDescriptorSize
               : views[v].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                  ? db.uniformBufferDescriptorSize
                  : ssbo_size;
            vkGetDescriptorEXT(dev, &get, size,
                               elements[views[v].element] +
                                  (texel ? 0 : raw_offset));
         }
         const VkDescriptorImageInfo storage_info = {
            .imageView = storage[g].view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         };
         const VkDescriptorImageInfo sampled_info = {
            .imageView = sampled[g].view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         };
         const VkDescriptorGetInfoEXT get_storage = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .data.pStorageImage = &storage_info,
         };
         const VkDescriptorGetInfoEXT get_sampled = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .data.pSampledImage = &sampled_info,
         };
         vkGetDescriptorEXT(dev, &get_storage, db.storageImageDescriptorSize,
                            elements[IMAGE_UAV]);
         vkGetDescriptorEXT(dev, &get_sampled, db.sampledImageDescriptorSize,
                            elements[IMAGE_SRV]);
         for (unsigned e = 0; e < GROUP_SIZE; ++e)
            memcpy(set + heap_offset + (g * GROUP_SIZE + e) * element_size,
                   elements[e], element_size);
      }

      const VkCommandBufferAllocateInfo cmd_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      VkCommandBuffer cmd;
      CHECK(vkAllocateCommandBuffers(dev, &cmd_info, &cmd));
      const VkCommandBufferBeginInfo begin = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      CHECK(vkBeginCommandBuffer(cmd, &begin));

      const VkImageSubresourceRange color = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                             1};
      VkImageMemoryBarrier to_general[2 * GROUPS];
      for (unsigned i = 0; i < 2 * GROUPS; ++i)
         to_general[i] = (VkImageMemoryBarrier){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .dstAccessMask =
               VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = i < GROUPS ? storage[i].image : sampled[i - GROUPS].image,
            .subresourceRange = color,
         };
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0,
                           NULL, 2 * GROUPS, to_general);
      const VkMemoryBarrier full = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
         .dstAccessMask =
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
      };
#define BARRIER()                                                              \
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,               \
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT |                   \
                           VK_PIPELINE_STAGE_HOST_BIT,                         \
                        0, 1, &full, 0, NULL, 0, NULL)

      for (unsigned g = 0; g < GROUPS; ++g) {
         const VkBufferImageCopy copy = {
            .bufferOffset = (SLOT_TEXELS * GROUPS + g) * REGION,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {8, 8, 1},
         };
         vkCmdCopyBufferToImage(cmd, data.buffer, sampled[g].image,
                                VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
      }
      BARRIER();

      const VkDescriptorBufferBindingInfoEXT binding = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
         .address = heap.address,
         .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
      };
      vkCmdBindDescriptorBuffersEXT(cmd, 1, &binding);
      const uint32_t indices[2] = {0, 0};
      const VkDeviceSize offsets[2] = {
         set_offset, set_offset + heap_offset + raw_offset - raw_heap_offset};
      vkCmdSetDescriptorBufferOffsetsEXT(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                         layout, 0, 2, indices, offsets);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                        pipelines[divergent]);
      for (uint32_t g = 0; g < (divergent ? 1 : GROUPS); ++g) {
         const uint32_t push[2] = {g, pass};
         vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                            sizeof(push), push);
         vkCmdDispatch(cmd, divergent ? GROUPS : 1, 1, 1);
      }
      BARRIER();
      for (unsigned g = 0; g < GROUPS; ++g) {
         const VkBufferImageCopy copy = {
            .bufferOffset = (SLOT_IMAGE * GROUPS + g) * REGION,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {8, 8, 1},
         };
         vkCmdCopyImageToBuffer(cmd, storage[g].image, VK_IMAGE_LAYOUT_GENERAL,
                                data.buffer, 1, &copy);
      }
      BARRIER();
      CHECK(vkEndCommandBuffer(cmd));

      const VkSubmitInfo submit = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
      vkFreeCommandBuffers(dev, pool, 1, &cmd);
      if (shim)
         continue;

      const unsigned before = failures;
      for (unsigned g = 0; g < GROUPS; ++g) {
         for (unsigned i = 0; i < TEXELS; ++i) {
            const uint32_t *v = (uint32_t *)out.map + (g * TEXELS + i) * 4;
            const uint32_t src = WORDS(SLOT_SRC, g)[i];
            const uint32_t cbv = WORDS(SLOT_CBV, g)[i % 16];
            const uint32_t texel = WORDS(SLOT_TEXELS, g)[i];
            expect(v[0], src, "typed buffer read", name, g, i);
            expect(v[1], src, "raw buffer read", name, g, i);
            expect(v[2], cbv, "constant buffer read", name, g, i);
            expect(v[3], texel, "texture read", name, g, i);
            expect(WORDS(SLOT_DST, g)[i], src + pass,
                   i & 1 ? "raw buffer store" : "typed buffer store", name, g,
                   i);
            expect(WORDS(SLOT_IMAGE, g)[i], cbv + pass, "image store", name, g,
                   i);
            expect(WORDS(SLOT_COUNTED, g)[i], texel ^ pass,
                   "store beside a counter", name, g, i);
            expect(WORDS(SLOT_COUNTER, g)[i], i ? 0xeeeeeeeeu : TEXELS,
                   "counter", name, g, i);
         }
      }
      printf("%s: %s\n", name, failures == before ? "pass" : "FAIL");
   }

   for (unsigned g = 0; g < GROUPS; ++g) {
      free_image(&storage[g]);
      free_image(&sampled[g]);
   }
   free_buffer(&heap);
   free_buffer(&out);
   free_buffer(&data);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyPipeline(dev, pipelines[0], NULL);
   vkDestroyPipeline(dev, pipelines[1], NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyDescriptorSetLayout(dev, set_layouts[0], NULL);
   vkDestroyDescriptorSetLayout(dev, set_layouts[1], NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   printf("%u failures\n", failures);
   return failures ? 1 : 0;
}
