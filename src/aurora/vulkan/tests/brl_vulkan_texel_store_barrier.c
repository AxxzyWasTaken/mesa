// SPDX-License-Identifier: MIT
/* brl-vulkan-texel-store-barrier: buffer barriers after storage texel buffer
 * stores.
 *
 * A store to a storage texel buffer writes a VkBuffer, but through the PBE like
 * an image store. On single-die AGX3 a VkBufferMemoryBarrier2 between two
 * launches of one compute stream keeps the weak ordering record also after such
 * stores: nothing flushes a cache before the reader. That is only correct if
 * the hardware makes PBE stores visible to a later launch at the same address,
 * and this is the test for it.
 *
 * Each round flushes, reads the buffer (which leaves its old values in the
 * caches), stores new values, records the buffer barrier and reads again, as
 * SSBO, atomic, UBO or indirect dispatch arguments. No cache is flushed between
 * the two reads, so a reader that is served an old line sees the old values.
 * The readers count wrong words; the test fails on any.
 *
 * A pass is evidence for the GPU it ran on, not proof. Two copies at the same
 * time add cache pressure. That the recorded barrier is the weak one is checked
 * by hk_cdm_barrier_stream.
 *
 * usage: brl-vulkan-texel-store-barrier [seconds per case, default 1]
 * exit status: 0 no wrong data, 1 wrong data, 2 the test could not run
 */
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "brl_vulkan_texel_store_barrier_shaders.h"

#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))
#define MAX_WORDS    (1u << 18)
#define UBO_WORDS    (1u << 14) /* the 64 KiB the UBO binding covers */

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

struct shader {
   const char *name;
   const uint32_t *code;
   size_t size;
   VkPipeline pipeline;
};
#define SHADER(label, array)                                                   \
   {.name = label, .code = array, .size = sizeof(array)}

/* The storage texel buffer view a writer uses, and its threads per word. */
static struct {
   struct shader s;
   VkFormat format;
   uint32_t threads_per_word;
} writers[] = {
   {SHADER("r32", write_r32), VK_FORMAT_R32_UINT, 1},
   {SHADER("r8", write_r8), VK_FORMAT_R8_UINT, 4},
   {SHADER("rgba32", write_rgba32), VK_FORMAT_R32G32B32A32_UINT, 1},
   {SHADER("r32+ssbo", write_mixed), VK_FORMAT_R32_UINT, 1},
};
static struct shader args_writer = SHADER("r32", write_args);

static struct {
   struct shader s;
   VkAccessFlags2 access;
} readers[] = {
   {SHADER("ssbo", read_ssbo), VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
   {SHADER("atomic", read_atomic),
    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
   {SHADER("ubo", read_ubo), VK_ACCESS_2_UNIFORM_READ_BIT},
};
static struct shader args_reader = SHADER("indirect", read_args);

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkPipelineLayout layout;
static VkCommandBuffer cb;
static VkFence fence;
static VkBuffer data_buf;
static struct {
   uint32_t wrong, launches;
} *result;

static void
create_pipeline(struct shader *s)
{
   const VkShaderModuleCreateInfo mi = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = s->size,
      .pCode = s->code};
   VkShaderModule module;
   CHECK(vkCreateShaderModule(dev, &mi, NULL, &module));
   const VkComputePipelineCreateInfo pi = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = module,
                .pName = "main"},
      .layout = layout};
   CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pi, NULL,
                                  &s->pipeline));
   vkDestroyShaderModule(dev, module, NULL);
}

static VkBuffer
create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
              VkMemoryPropertyFlags props, void **map)
{
   const VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                  .size = size,
                                  .usage = usage};
   VkBuffer buf;
   CHECK(vkCreateBuffer(dev, &bi, NULL, &buf));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, buf, &mr);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t type = 0;
   while (type < mp.memoryTypeCount &&
          (!(mr.memoryTypeBits & (1u << type)) ||
           (mp.memoryTypes[type].propertyFlags & props) != props))
      ++type;
   if (type == mp.memoryTypeCount)
      die("no memory type with properties 0x%x", props);
   const VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = type};
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev, &ai, NULL, &mem));
   CHECK(vkBindBufferMemory(dev, buf, mem, 0));
   if (map)
      CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, map));
   return buf;
}

/* A barrier of the data buffer only: a VkMemoryBarrier2 would also cover image
 * stores and always flush after PBE writes. */
static void
buffer_barrier(VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
               VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
{
   const VkBufferMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = data_buf,
      .size = VK_WHOLE_SIZE};
   const VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .bufferMemoryBarrierCount = 1,
                                 .pBufferMemoryBarriers = &b};
   vkCmdPipelineBarrier2(cb, &dep);
}

/* Makes everything visible to the next launch, whatever it reads. */
static void
full_flush(void)
{
   const VkMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask =
         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
   const VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .memoryBarrierCount = 1,
                                 .pMemoryBarriers = &b};
   vkCmdPipelineBarrier2(cb, &dep);
}

static void
push_values(uint32_t words, uint32_t seed, uint32_t first)
{
   const uint32_t push[3] = {words, seed, first};
   vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                      push);
}

/* groups == 0: take the arguments from the data buffer. */
static void
dispatch(const struct shader *s, uint32_t groups)
{
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipeline);
   if (groups)
      vkCmdDispatch(cb, groups, 1, 1);
   else
      vkCmdDispatchIndirect(cb, data_buf, 0);
}

static double
now(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Runs one writer/reader pair for `seconds`; returns the number of wrong reads.
 * `args`: the reader is dispatched with the arguments the writer stored. */
static uint64_t
run_case(const struct shader *writer, uint32_t writer_groups,
         const struct shader *reader, VkAccessFlags2 reader_access, bool args,
         VkDescriptorSet set, uint32_t words, double seconds,
         uint64_t *barriers)
{
   static uint32_t seed;
   const VkPipelineStageFlags2 compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 reader_stage =
      args ? VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT : compute;
   const uint32_t rounds = words >= MAX_WORDS ? 16 : words >= 4096 ? 64 : 256;
   const uint32_t reader_groups = (words + 63) / 64;
   /* The read that fills the caches must not write, see the barrier after it. */
   const struct shader *first_reader =
      reader_access & VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT ? &readers[0].s
                                                           : reader;
   uint64_t wrong = 0, count = 0;
   const double end = now() + seconds;
   do {
      result->wrong = result->launches = 0;
      const VkCommandBufferBeginInfo begin = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
      CHECK(vkBeginCommandBuffer(cb, &begin));
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                              &set, 0, NULL);
      /* Valid contents, and valid dispatch arguments, before the first read. */
      push_values(words, ++seed, 0);
      dispatch(writer, writer_groups);
      full_flush();
      for (uint32_t r = 0; r < rounds; ++r) {
         const uint32_t first = (r * 37u) % words;
         push_values(words, seed, first);
         dispatch(first_reader, args ? 0 : reader_groups);
         /* Write after read: ordering only, so that nothing is flushed here. */
         buffer_barrier(reader_stage, 0, compute, 0);
         push_values(words, ++seed, first);
         dispatch(writer, writer_groups);
         buffer_barrier(compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        reader_stage, reader_access);
         dispatch(reader, args ? 0 : reader_groups);
         full_flush();
      }
      const VkMemoryBarrier2 host = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = compute,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
         .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
      const VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                    .memoryBarrierCount = 1,
                                    .pMemoryBarriers = &host};
      vkCmdPipelineBarrier2(cb, &dep);
      CHECK(vkEndCommandBuffer(cb));
      const VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                               .commandBufferCount = 1,
                               .pCommandBuffers = &cb};
      CHECK(vkQueueSubmit(queue, 1, &si, fence));
      CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 20000000000ull));
      CHECK(vkResetFences(dev, 1, &fence));
      /* An indirect launch with too few groups does not count itself. */
      const uint32_t missing = 2 * rounds - result->launches;
      if (args ? result->launches == 0 : missing != 0)
         die("%u of %u readers ran", result->launches, 2 * rounds);
      wrong += result->wrong + missing;
      count += rounds;
   } while (now() < end);

   printf("%-9s -> %-8s %6u words %8llu barriers %llu wrong%s\n", writer->name,
          reader->name, words, (unsigned long long)count,
          (unsigned long long)wrong, wrong ? "  STALE" : "");
   fflush(stdout);
   *barriers += count;
   return wrong;
}

int
main(int argc, char **argv)
{
   const double seconds = argc > 1 ? atof(argv[1]) : 1.0;

   const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                                  .apiVersion = VK_API_VERSION_1_3};
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app};
   VkInstance inst;
   CHECK(vkCreateInstance(&ici, NULL, &inst));
   uint32_t n = 1;
   const VkResult er = vkEnumeratePhysicalDevices(inst, &n, &pdev);
   if ((er != VK_SUCCESS && er != VK_INCOMPLETE) || n == 0)
      die("no Vulkan device");
   VkPhysicalDeviceVulkan12Properties p12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &p12};
   vkGetPhysicalDeviceProperties2(pdev, &props);
   printf("device %s, driver %s\n", props.properties.deviceName,
          p12.driverInfo);

   VkQueueFamilyProperties qf[16];
   uint32_t nq = ARRAY_LEN(qf);
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nq, qf);
   uint32_t family = 0;
   while (family < nq && !(qf[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
      ++family;
   if (family == nq)
      die("no compute queue");

   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE};
   const VkPhysicalDeviceFeatures features = {
      .shaderStorageImageExtendedFormats = VK_TRUE};
   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &prio};
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .pEnabledFeatures = &features};
   CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
   vkGetDeviceQueue(dev, family, 0, &queue);

   static const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
   VkDescriptorSetLayoutBinding bindings[ARRAY_LEN(types)];
   VkDescriptorPoolSize sizes[ARRAY_LEN(types)];
   for (uint32_t b = 0; b < ARRAY_LEN(types); ++b) {
      bindings[b] = (VkDescriptorSetLayoutBinding){
         .binding = b,
         .descriptorType = types[b],
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
      sizes[b] = (VkDescriptorPoolSize){.type = types[b],
                                        .descriptorCount = ARRAY_LEN(writers)};
   }
   const VkDescriptorSetLayoutCreateInfo sli = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_LEN(bindings),
      .pBindings = bindings};
   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(dev, &sli, NULL, &set_layout));
   const VkPushConstantRange range = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                                      .size = 12};
   const VkPipelineLayoutCreateInfo pli = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &range};
   CHECK(vkCreatePipelineLayout(dev, &pli, NULL, &layout));
   for (uint32_t i = 0; i < ARRAY_LEN(writers); ++i)
      create_pipeline(&writers[i].s);
   for (uint32_t i = 0; i < ARRAY_LEN(readers); ++i)
      create_pipeline(&readers[i].s);
   create_pipeline(&args_writer);
   create_pipeline(&args_reader);

   data_buf = create_buffer(MAX_WORDS * 4ull,
                            VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, NULL);
   const VkBuffer result_buf =
      create_buffer(sizeof(*result), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    (void **)&result);

   /* One set per writer: they differ in the format of the texel buffer view. */
   const VkDescriptorPoolCreateInfo dpi = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = ARRAY_LEN(writers),
      .poolSizeCount = ARRAY_LEN(sizes),
      .pPoolSizes = sizes};
   VkDescriptorPool pool;
   CHECK(vkCreateDescriptorPool(dev, &dpi, NULL, &pool));
   VkDescriptorSet sets[ARRAY_LEN(writers)];
   for (uint32_t i = 0; i < ARRAY_LEN(writers); ++i) {
      const VkDescriptorSetAllocateInfo ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &set_layout};
      CHECK(vkAllocateDescriptorSets(dev, &ai, &sets[i]));
      const VkBufferViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
         .buffer = data_buf,
         .format = writers[i].format,
         .range = VK_WHOLE_SIZE};
      VkBufferView view;
      CHECK(vkCreateBufferView(dev, &vi, NULL, &view));
      const VkDescriptorBufferInfo infos[ARRAY_LEN(types)] = {
         [1] = {.buffer = data_buf, .range = VK_WHOLE_SIZE},
         [2] = {.buffer = result_buf, .range = VK_WHOLE_SIZE},
         [3] = {.buffer = data_buf, .range = UBO_WORDS * 4ull}};
      VkWriteDescriptorSet writes[ARRAY_LEN(types)];
      for (uint32_t b = 0; b < ARRAY_LEN(types); ++b)
         writes[b] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = sets[i],
            .dstBinding = b,
            .descriptorCount = 1,
            .descriptorType = types[b],
            .pBufferInfo = &infos[b],
            .pTexelBufferView = &view};
      vkUpdateDescriptorSets(dev, ARRAY_LEN(writes), writes, 0, NULL);
   }

   const VkCommandPoolCreateInfo cpi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = family};
   VkCommandPool cmd_pool;
   CHECK(vkCreateCommandPool(dev, &cpi, NULL, &cmd_pool));
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cmd_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1};
   CHECK(vkAllocateCommandBuffers(dev, &cai, &cb));
   const VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   CHECK(vkCreateFence(dev, &fi, NULL, &fence));

   uint64_t wrong = 0, barriers = 0;
   static const uint32_t word_counts[] = {64, 4096, MAX_WORDS};
   for (uint32_t w = 0; w < ARRAY_LEN(writers); ++w) {
      for (uint32_t r = 0; r < ARRAY_LEN(readers); ++r) {
         for (uint32_t c = 0; c < ARRAY_LEN(word_counts); ++c) {
            uint32_t words = word_counts[c];
            if (readers[r].access == VK_ACCESS_2_UNIFORM_READ_BIT &&
                words > UBO_WORDS)
               words = UBO_WORDS;
            const uint32_t groups =
               (words * writers[w].threads_per_word + 63) / 64;
            wrong +=
               run_case(&writers[w].s, groups, &readers[r].s, readers[r].access,
                        false, sets[w], words, seconds, &barriers);
         }
      }
   }
   wrong += run_case(&args_writer, 1, &args_reader,
                     VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, true, sets[0], 3,
                     seconds, &barriers);

   printf("%s: %llu wrong after %llu buffer barriers\n",
          wrong ? "FAIL" : "PASS", (unsigned long long)wrong,
          (unsigned long long)barriers);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);
   return wrong ? 1 : 0;
}
