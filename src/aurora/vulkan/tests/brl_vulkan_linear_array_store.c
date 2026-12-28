/* SPDX-License-Identifier: MIT */
/* brl-vulkan-linear-array-store: storage writes to linear images through 2D
 * array views.
 *
 * An image with VK_IMAGE_TILING_LINEAR has one layer, but a view of it may
 * still be an array. One with the linear DRM format modifier can have more
 * layers. Every case fills an image with a background, stores a pattern to one
 * layer from a compute shader, copies all layers to a buffer and compares every
 * texel:
 *   - stores through a 2D view of the first layer,
 *   - stores to the first and to the last layer of a 2D array view,
 *   - stores to the layer after the last, which must leave the image as it was
 *     (robustImageAccess).
 * Tiled images take the same cases as a reference.
 *
 * usage: brl-vulkan-linear-array-store
 */
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "brl_vulkan_linear_array_store_shaders.h"

#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))
#define SIZE         64u
#define BACKGROUND   0x5au
#define COLOR        VK_IMAGE_ASPECT_COLOR_BIT
#define MAX_LAYERS   4u
#define BUFFER_SIZE  (SIZE * SIZE * 16 * MAX_LAYERS)
#define MOD_LINEAR   0 /* DRM_FORMAT_MOD_LINEAR */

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

static const struct {
   VkFormat format;
   const char *name;
   unsigned channel_bytes, channels;
} formats[] = {
   {VK_FORMAT_R8_UINT, "R8", 1, 1},
   {VK_FORMAT_R8G8B8A8_UINT, "RGBA8", 1, 4},
   {VK_FORMAT_R32_UINT, "R32", 4, 1},
   {VK_FORMAT_R16G16B16A16_UINT, "RGBA16", 2, 4},
   {VK_FORMAT_R32G32B32A32_UINT, "RGBA32", 4, 4},
};

enum shader { STORE_2D, STORE_ARRAY, NUM_SHADERS };

enum which { FIRST, LAST, OUTSIDE };

static const struct {
   const char *name;
   enum shader shader;
   enum which layer;
} cases[] = {
   {"2D", STORE_2D, FIRST},
   {"2D array", STORE_ARRAY, FIRST},
   {"2D array, last layer", STORE_ARRAY, LAST},
   {"2D array, no such layer", STORE_ARRAY, OUTSIDE},
};

static const struct image_kind {
   const char *name;
   VkImageTiling tiling;
   uint32_t layers;
} kinds[] = {
   {"linear", VK_IMAGE_TILING_LINEAR, 1},
   {"linear modifier", VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, 1},
   {"linear modifier", VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, MAX_LAYERS},
   {"optimal", VK_IMAGE_TILING_OPTIMAL, 1},
   {"optimal", VK_IMAGE_TILING_OPTIMAL, MAX_LAYERS},
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;
static VkDescriptorSetLayout set_layout;
static VkDescriptorSet set;
static VkPipelineLayout layout;
static VkPipeline pipelines[NUM_SHADERS];
static VkBuffer buffers[2]; /* the background, and the result */
static uint8_t *maps[2];
static bool modifiers; /* VK_EXT_image_drm_format_modifier */

static VkDeviceMemory
allocate(VkMemoryRequirements req, VkMemoryPropertyFlags want)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if (!(req.memoryTypeBits & (1u << i)) ||
          (mp.memoryTypes[i].propertyFlags & want) != want)
         continue;
      const VkMemoryAllocateInfo info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = i,
      };
      VkDeviceMemory memory;
      CHECK(vkAllocateMemory(dev, &info, NULL, &memory));
      return memory;
   }
   die("no memory type for 0x%x", want);
   return VK_NULL_HANDLE;
}

static void
create_device(VkInstance instance)
{
   uint32_t n = 1;
   VkResult result = vkEnumeratePhysicalDevices(instance, &n, &pdev);
   if ((result != VK_SUCCESS && result != VK_INCOMPLETE) || !n)
      die("no Vulkan device");

   VkPhysicalDeviceDriverProperties driver = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
   };
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &driver,
   };
   vkGetPhysicalDeviceProperties2(pdev, &props);
   printf("%s, %s %s\n", props.properties.deviceName, driver.driverName,
          driver.driverInfo);

   VkQueueFamilyProperties families[8];
   n = ARRAY_LEN(families);
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &n, families);
   uint32_t family = 0;
   while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
      family++;
   if (family == n)
      die("no compute queue");

   VkExtensionProperties extensions[512];
   n = ARRAY_LEN(extensions);
   result = vkEnumerateDeviceExtensionProperties(pdev, NULL, &n, extensions);
   if (result != VK_SUCCESS && result != VK_INCOMPLETE)
      die("vkEnumerateDeviceExtensionProperties = %d", result);
   static const char *const wanted[] = {
      VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
   };
   for (uint32_t i = 0; i < n; ++i)
      modifiers |= !strcmp(extensions[i].extensionName, wanted[0]);

   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .robustImageAccess = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f13,
      .features.shaderStorageImageWriteWithoutFormat = VK_TRUE,
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = modifiers,
      .ppEnabledExtensionNames = wanted,
   };
   CHECK(vkCreateDevice(pdev, &info, NULL, &dev));
   vkGetDeviceQueue(dev, family, 0, &queue);
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = family,
   };
   CHECK(vkCreateCommandPool(dev, &pool_info, NULL, &pool));
}

static void
create_pipelines(void)
{
   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(vkCreateDescriptorSetLayout(dev, &set_info, NULL, &set_layout));
   const VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &range,
   };
   CHECK(vkCreatePipelineLayout(dev, &layout_info, NULL, &layout));

   const VkShaderModuleCreateInfo modules[NUM_SHADERS] = {
      [STORE_2D] = {.codeSize = sizeof(store_2d), .pCode = store_2d},
      [STORE_ARRAY] = {.codeSize = sizeof(store_array), .pCode = store_array},
   };
   for (unsigned i = 0; i < NUM_SHADERS; ++i) {
      VkShaderModuleCreateInfo module_info = modules[i];
      module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
      VkShaderModule module;
      CHECK(vkCreateShaderModule(dev, &module_info, NULL, &module));
      const VkComputePipelineCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .module = module,
                   .pName = "main"},
         .layout = layout,
      };
      CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                     &pipelines[i]));
      vkDestroyShaderModule(dev, module, NULL);
   }

   const VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &size,
   };
   VkDescriptorPool sets;
   CHECK(vkCreateDescriptorPool(dev, &pool_info, NULL, &sets));
   const VkDescriptorSetAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = sets,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(vkAllocateDescriptorSets(dev, &info, &set));
}

static void
create_buffers(void)
{
   for (unsigned i = 0; i < 2; ++i) {
      const VkBufferCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = BUFFER_SIZE,
         .usage = i ? VK_BUFFER_USAGE_TRANSFER_DST_BIT
                    : VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      CHECK(vkCreateBuffer(dev, &info, NULL, &buffers[i]));
      VkMemoryRequirements req;
      vkGetBufferMemoryRequirements(dev, buffers[i], &req);
      VkDeviceMemory memory =
         allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      CHECK(vkBindBufferMemory(dev, buffers[i], memory, 0));
      CHECK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, (void **)&maps[i]));
   }
   memset(maps[0], BACKGROUND, BUFFER_SIZE);
}

static void
barrier(VkCommandBuffer cb)
{
   const VkMemoryBarrier all = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
   };
   vkCmdPipelineBarrier(
      cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
      &all, 0, NULL, 0, NULL);
}

/* The value of a channel of a texel after the case */
static uint32_t
expected(unsigned f, bool stored, uint32_t x, uint32_t y, unsigned channel)
{
   const uint32_t v[4] = {x + 1, y + 1, (x ^ y) + 1, x + y + 1};
   uint32_t background;
   memset(&background, BACKGROUND, 4);
   if (formats[f].channel_bytes < 4)
      background &= (1u << (8 * formats[f].channel_bytes)) - 1;
   return stored ? v[channel] : background;
}

/* Whether the driver has such images */
static bool
supported(const struct image_kind *kind, VkFormat format,
          VkImageUsageFlags usage)
{
   const VkPhysicalDeviceImageDrmFormatModifierInfoEXT modifier = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
      .drmFormatModifier = MOD_LINEAR,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   const bool drm = kind->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   if (drm && !modifiers)
      return false;
   const VkPhysicalDeviceImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = drm ? &modifier : NULL,
      .format = format,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = kind->tiling,
      .usage = usage,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
   };
   return vkGetPhysicalDeviceImageFormatProperties2(pdev, &info, &props) ==
             VK_SUCCESS &&
          props.imageFormatProperties.maxArrayLayers >= kind->layers;
}

/* Returns the number of wrong texels, or -1 without such images. */
static int
run(unsigned f, unsigned c, const struct image_kind *kind)
{
   const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (!supported(kind, formats[f].format, usage))
      return -1;

   const bool array = cases[c].shader == STORE_ARRAY;
   const int layer = cases[c].layer == FIRST  ? 0
                     : cases[c].layer == LAST ? (int)kind->layers - 1
                                              : (int)kind->layers;
   const uint64_t linear = MOD_LINEAR;
   const VkImageDrmFormatModifierListCreateInfoEXT modifier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
      .drmFormatModifierCount = 1,
      .pDrmFormatModifiers = &linear,
   };
   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = kind->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT
                  ? &modifier
                  : NULL,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = formats[f].format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = kind->layers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = kind->tiling,
      .usage = usage,
   };
   VkImage image;
   CHECK(vkCreateImage(dev, &image_info, NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   VkDeviceMemory memory = allocate(req, 0);
   CHECK(vkBindImageMemory(dev, image, memory, 0));
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = formats[f].format,
      .subresourceRange = {COLOR, 0, 1, 0, array ? kind->layers : 1},
   };
   VkImageView view;
   CHECK(vkCreateImageView(dev, &view_info, NULL, &view));
   const VkDescriptorImageInfo descriptor = {
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = &descriptor,
   };
   vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);
   memset(maps[1], 0, BUFFER_SIZE);

   const VkCommandBufferAllocateInfo cb_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(vkAllocateCommandBuffers(dev, &cb_info, &cb));
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cb, &begin));
   const VkImageMemoryBarrier to_general = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange = {COLOR, 0, 1, 0, kind->layers},
   };
   vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                        &to_general);
   const VkBufferImageCopy copy = {
      .imageSubresource = {COLOR, 0, 0, kind->layers},
      .imageExtent = {SIZE, SIZE, 1},
   };
   vkCmdCopyBufferToImage(cb, buffers[0], image, VK_IMAGE_LAYOUT_GENERAL, 1,
                          &copy);
   barrier(cb);
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                     pipelines[cases[c].shader]);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                           &set, 0, NULL);
   vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &layer);
   vkCmdDispatch(cb, SIZE / 8, SIZE / 8, 1);
   barrier(cb);
   vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_GENERAL, buffers[1], 1,
                          &copy);
   barrier(cb);
   CHECK(vkEndCommandBuffer(cb));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   };
   CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   int wrong = 0;
   const unsigned bytes = formats[f].channel_bytes;
   for (unsigned i = 0; i < SIZE * SIZE * kind->layers; ++i) {
      const bool stored = i / (SIZE * SIZE) == (unsigned)layer;
      bool same = true;
      for (unsigned j = 0; j < formats[f].channels; ++j) {
         uint32_t got = 0;
         memcpy(&got, maps[1] + (i * formats[f].channels + j) * bytes, bytes);
         same &= got == expected(f, stored, i % SIZE, i / SIZE % SIZE, j);
      }
      wrong += !same;
   }

   vkFreeCommandBuffers(dev, pool, 1, &cb);
   vkDestroyImageView(dev, view, NULL);
   vkDestroyImage(dev, image, NULL);
   vkFreeMemory(dev, memory, NULL);
   return wrong;
}

int
main(void)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&info, NULL, &instance));
   create_device(instance);
   create_buffers();
   create_pipelines();

   unsigned ran = 0, failed = 0;
   for (unsigned k = 0; k < ARRAY_LEN(kinds); ++k) {
      for (unsigned c = 0; c < ARRAY_LEN(cases); ++c) {
         for (unsigned f = 0; f < ARRAY_LEN(formats); ++f) {
            const int wrong = run(f, c, &kinds[k]);
            if (wrong < 0)
               continue;
            ran++;
            failed += wrong != 0;
            printf("%-4s %-15s layers %u  %-23s %-6s %d of %u texels wrong\n",
                   wrong ? "FAIL" : "ok", kinds[k].name, kinds[k].layers,
                   cases[c].name, formats[f].name, wrong,
                   SIZE * SIZE * kinds[k].layers);
         }
      }
   }
   printf("%s: %u of %u cases failed\n", failed ? "FAIL" : "PASS", failed, ran);

   CHECK(vkDeviceWaitIdle(dev));
   return failed || !ran;
}
