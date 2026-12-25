/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Submit packing on a device whose memory may get a second GPU address (run
 * under the no-op DRM shim, one run per chip).
 *
 * With VK_KHR_external_memory_fd enabled and nothing aliased, a command buffer
 * keeps its lighter barriers and lists them as patch sites, which are written
 * when the first alias appears (hk_cdm_alias_scope()). That can be after a
 * submission, whose packet no patch reaches. So the packet has to hold, from
 * the start, what it would hold had the alias been there all along: record
 * chains of dispatches through the API, look at each packet as the driver
 * finishes it, and compare it word for word with one put together from the
 * recordings.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "hk_cmd_buffer.h"
#include "hk_device.h"

#include "aurora_packtest_shaders.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s: check failed: %s\n", __FILE__, __LINE__,  \
                 context, #x);                                                 \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

#define LANES       1024u
#define SLOTS 264u
#define MAX_CBS     242u
#define MAX_PACKETS 8u

static const char *context = "setup";

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

#define INSTANCE_FUNCTIONS(X)                                                  \
   X(CreateDevice) X(DestroyInstance) X(EnumeratePhysicalDevices)              \
   X(GetDeviceProcAddr) X(GetPhysicalDeviceProperties)
#define DEVICE_FUNCTIONS(X)                                                    \
   X(AllocateCommandBuffers) X(AllocateDescriptorSets) X(AllocateMemory)       \
   X(BeginCommandBuffer) X(BindBufferMemory) X(CmdBindDescriptorSets)          \
   X(CmdBindPipeline) X(CmdDispatch) X(CmdPipelineBarrier)                     \
   X(CmdPushConstants) X(CreateBuffer) X(CreateCommandPool)                    \
   X(CreateComputePipelines) X(CreateDescriptorPool)                           \
   X(CreateDescriptorSetLayout) X(CreatePipelineLayout) X(CreateShaderModule)  \
   X(DestroyBuffer) X(DestroyCommandPool) X(DestroyDescriptorPool)             \
   X(DestroyDescriptorSetLayout) X(DestroyDevice) X(DestroyPipeline)           \
   X(DestroyPipelineLayout) X(DestroyShaderModule) X(EndCommandBuffer)         \
   X(FreeCommandBuffers) X(FreeMemory) X(GetBufferMemoryRequirements)          \
   X(GetDeviceQueue) X(QueueSubmit) X(QueueWaitIdle) X(UpdateDescriptorSets)

static struct {
#define X(name) PFN_vk##name name;
   INSTANCE_FUNCTIONS(X)
   DEVICE_FUNCTIONS(X)
#undef X
} vk;

/* How the device orders accesses through a second address. */
enum rule {
   RULE_NONE,       /* nothing enabled can alias memory */
   RULE_RESOURCE,   /* VK_KHR_external_memory_fd: while a resource may alias */
   RULE_DEVICE,     /* always (hk_device::may_alias_memory) */
};

static VkDevice dev;
static struct hk_device *hk;
static VkQueue queue;
static VkCommandPool pool;
static VkPipeline pipeline;
static VkPipelineLayout layout;
static VkDescriptorSet set;

/* The packets built since the last take_packets(). */
struct packet {
   uint32_t *words;
   size_t count;
   unsigned launches;
   bool leading; /* hk_cs::leading_barrier_end is behind the first word */
};
static struct packet packets[MAX_PACKETS];
static unsigned packet_count;

void __real_hk_pack_finish_sync(struct hk_cmd_buffer *packet, struct hk_cs *cs);
void __wrap_hk_pack_finish_sync(struct hk_cmd_buffer *packet, struct hk_cs *cs);

/* Called once a packet's stream is complete, its terminate included. */
void
__wrap_hk_pack_finish_sync(struct hk_cmd_buffer *packet, struct hk_cs *cs)
{
   const size_t size = (uint8_t *)cs->current - (uint8_t *)cs->start;
   CHECK(packet_count < MAX_PACKETS && size && size % sizeof(uint32_t) == 0);
   struct packet *p = &packets[packet_count++];
   p->words = malloc(size);
   CHECK(p->words);
   memcpy(p->words, cs->start, size);
   p->count = size / sizeof(uint32_t);
   p->launches = cs->stats.cmds;
   p->leading = cs->leading_barrier_end == (uint32_t *)cs->start + 1;
   CHECK(p->leading || !cs->leading_barrier_end);
   /* No patch can reach a packet, so it must not count sites. */
   CHECK(cs->alias_sites == 0);
   __real_hk_pack_finish_sync(packet, cs);
}

static void
drop_packets(void)
{
   for (unsigned i = 0; i < packet_count; ++i)
      free(packets[i].words);
   packet_count = 0;
}

/* The packet of a submission that must have built exactly one. */
static struct packet
take_packet(void)
{
   CHECK(packet_count == 1);
   packet_count = 0;
   return packets[0];
}

static bool
same_packet(const struct packet *a, const struct packet *b)
{
   return a->count == b->count && a->launches == b->launches &&
          !memcmp(a->words, b->words, a->count * sizeof(uint32_t));
}

/* The strong flush as the driver records it. */
static uint32_t
flush_word(bool memory)
{
   uint8_t packed[AGX3_CDM_BARRIER_SIZE];
   CHECK(hk_cdm_pack_visibility_flush(hk, memory, packed));
   return agx3_cmdstream_load_le32(packed);
}

/* A shape to record: `cbs` command buffers of `dispatches` dependent dispatches
 * each. The dependency on the previous command buffer is either the barrier at
 * its end or one at the start of the next. With `opens`, every stream opens with
 * a flush, as behind graphics. */
struct shape {
   const char *name;
   unsigned cbs, dispatches;
   bool leading;
   bool opens;
};

static const struct shape shapes[] = {
   {"chain242", 242, 1, false},
   {"multi", 36, 7, false},
   {"multi-tail", 48, 3, true},
   {"multi-open", 48, 3, true, true},
};

static void
barrier(VkCommandBuffer cb)
{
   const VkMemoryBarrier info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
   };
   vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &info, 0,
                         NULL, 0, NULL);
}

static void
record(const struct shape *s, VkCommandBuffer *cbs)
{
   const VkCommandBufferAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = s->cbs,
   };
   CHECK(s->cbs <= MAX_CBS && s->cbs * s->dispatches < SLOTS);
   VK(vk.AllocateCommandBuffers(dev, &info, cbs));
   unsigned slot = 0;
   for (unsigned c = 0; c < s->cbs; ++c) {
      const VkCommandBufferBeginInfo begin = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      VK(vk.BeginCommandBuffer(cbs[c], &begin));
      if (s->leading && c)
         barrier(cbs[c]);
      if (s->opens) {
         VK_FROM_HANDLE(hk_cmd_buffer, cmd, cbs[c]);
         hk_cdm_visibility_flush(hk, hk_cmd_buffer_get_cs(cmd, true),
                                 hk_cmd_alias_scope(cmd));
      }
      vk.CmdBindPipeline(cbs[c], VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
      vk.CmdBindDescriptorSets(cbs[c], VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                               1, &set, 0, NULL);
      for (unsigned d = 0; d < s->dispatches; ++d, ++slot) {
         const uint32_t push[4] = {slot * LANES, (slot + 1) * LANES, slot, 1};
         vk.CmdPushConstants(cbs[c], layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(push), push);
         vk.CmdDispatch(cbs[c], LANES / 64, 1, 1);
         if (!s->leading || d + 1 < s->dispatches)
            barrier(cbs[c]);
      }
      VK(vk.EndCommandBuffer(cbs[c]));
   }
}

static void
submit(const struct shape *s, const VkCommandBuffer *cbs)
{
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = s->cbs,
      .pCommandBuffers = cbs,
   };
   VK(vk.QueueSubmit(queue, 1, &info, VK_NULL_HANDLE));
   VK(vk.QueueWaitIdle(queue));
}

static struct hk_cs *
stream(VkCommandBuffer cb)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   CHECK(list_is_singular(&cmd->control_streams));
   struct hk_cs *cs =
      list_first_entry(&cmd->control_streams, struct hk_cs, node);
   CHECK(cs->type == HK_CS_CDM && cs->cmd == cmd && !cs->stream_linked);
   return cs;
}

/* The number of patch sites of the recordings, each of which must (not) hold
 * the memory-scoped flush by now. */
static unsigned
count_sites(const struct shape *s, const VkCommandBuffer *cbs, bool patched)
{
   unsigned sites = 0;
   for (unsigned c = 0; c < s->cbs; ++c) {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cbs[c]);
      const struct hk_cs *cs = stream(cbs[c]);
      unsigned n = 0;
      util_dynarray_foreach(&cmd->alias_sites, struct hk_alias_site, site) {
         CHECK(site->value == hk->host_alias.flush_word);
         CHECK((*site->word == site->value) == patched);
         n++;
      }
      CHECK(n == cs->alias_sites);
      sites += n;
   }
   return sites;
}

/* What the packet of the recordings must hold: their streams back to back, with
 * every patch site written, and between two of them the strong flush, with
 * memory scope where `memory`. The end takes the scope too, but gets no flush
 * otherwise. */
static struct packet
expect_packet(const struct shape *s, const VkCommandBuffer *cbs, bool memory)
{
   const uint32_t strong = flush_word(memory);
   struct packet p = {0};
   size_t capacity = 1;
   for (unsigned c = 0; c < s->cbs; ++c) {
      const struct hk_cs *cs = stream(cbs[c]);
      capacity += (uint32_t *)cs->current - (uint32_t *)cs->start;
   }
   p.words = calloc(capacity, sizeof(uint32_t));
   CHECK(p.words);

   for (unsigned c = 0; c < s->cbs; ++c) {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cbs[c]);
      const struct hk_cs *cs = stream(cbs[c]);
      const uint32_t *start = cs->start;
      const size_t count = (uint32_t *)cs->current - start;
      const size_t terminate = AGX3_CDM_STREAM_TERMINATE_SIZE / sizeof(uint32_t);
      CHECK(count > terminate + 1);

      uint32_t *words = malloc(count * sizeof(uint32_t));
      CHECK(words);
      memcpy(words, start, count * sizeof(uint32_t));
      util_dynarray_foreach(&cmd->alias_sites, struct hk_alias_site, site) {
         const size_t at = site->word - start;
         CHECK(at < count - terminate);
         words[at] = site->value;
      }

      /* An opening barrier replaces the record before it, and keeps the memory
       * scope that one has. */
      size_t skip = 0;
      if (cs->leading_barrier_end == (const void *)(start + 1) && p.count) {
         CHECK(!memory || (words[0] | strong) == strong);
         p.words[p.count - 1] = memory ? strong : words[0];
         skip = 1;
      }
      const size_t body = count - terminate - skip;
      memcpy(p.words + p.count, words + skip, body * sizeof(uint32_t));
      p.count += body;
      if (memory || c + 1 < s->cbs)
         p.words[p.count - 1] = strong;
      p.launches += cs->stats.cmds;
      if (c + 1 == s->cbs) {
         memcpy(p.words + p.count, words + count - terminate,
                terminate * sizeof(uint32_t));
         p.count += terminate;
      }
      free(words);
   }
   CHECK(p.count <= capacity);
   return p;
}

static void
check_packet(const struct shape *s, const VkCommandBuffer *cbs,
             const struct packet *got, bool memory)
{
   CHECK(got->launches == s->cbs * s->dispatches);
   CHECK(got->leading == s->opens);
   struct packet want = expect_packet(s, cbs, memory);
   if (!same_packet(got, &want)) {
      fprintf(stderr, "%s: %zu words, expected %zu\n", context, got->count,
              want.count);
      for (size_t i = 0; i < MIN2(got->count, want.count); ++i) {
         if (got->words[i] != want.words[i]) {
            fprintf(stderr, "  word %zu: 0x%08x, expected 0x%08x\n", i,
                    got->words[i], want.words[i]);
            break;
         }
      }
      exit(1);
   }
   free(want.words);
}

/* Without an alias all along, or with one that every barrier knows of as it is
 * recorded: one packet, and nothing for a patch to write. */
static void
check_static(const struct shape *s, bool memory)
{
   VkCommandBuffer cbs[MAX_CBS];
   record(s, cbs);
   CHECK(count_sites(s, cbs, false) == 0);
   submit(s, cbs);
   struct packet p = take_packet();
   check_packet(s, cbs, &p, memory);
   free(p.words);
   vk.FreeCommandBuffers(dev, pool, s->cbs, cbs);
}

/* An alias that appears after the recordings were submitted, between two
 * submissions of them, and goes away again. */
static void
check_late_alias(const struct shape *s)
{
   VkCommandBuffer cbs[MAX_CBS];
   record(s, cbs);
   const unsigned sites = count_sites(s, cbs, false);
   CHECK(sites >= s->cbs * (s->dispatches > 1 ? 2 : 1));

   /* One command, with memory scope at every site, though the recordings keep
    * their lighter records. */
   submit(s, cbs);
   struct packet first = take_packet();
   check_packet(s, cbs, &first, true);
   CHECK(count_sites(s, cbs, false) == sites);

   /* Again, from the pack cache or built anew. */
   submit(s, cbs);
   CHECK(packet_count <= 1);
   if (packet_count) {
      struct packet again = take_packet();
      CHECK(same_packet(&first, &again));
      free(again.words);
   }

   /* The alias appears: it writes the recordings, not the packets of the
    * submissions before it. Those may still wait to run, and must hold what the
    * written recordings now pack to. */
   hk_device_alias_get(hk, 1, HK_ALIAS_CAUSE_SPARSE);
   CHECK(hk_cdm_alias_scope(hk));
   CHECK(count_sites(s, cbs, true) == sites);
   submit(s, cbs);
   struct packet during = take_packet();
   check_packet(s, cbs, &during, true);
   CHECK(same_packet(&first, &during));
   free(during.words);

   /* It goes away: the packet built meanwhile does not stand for this state,
    * and the recordings stay written. */
   hk_device_alias_put(hk, 1);
   CHECK(!hk_cdm_alias_scope(hk));
   submit(s, cbs);
   struct packet after = take_packet();
   CHECK(same_packet(&first, &after));
   CHECK(count_sites(s, cbs, true) == sites);
   free(after.words);

   free(first.words);
   vk.FreeCommandBuffers(dev, pool, s->cbs, cbs);
}

/* An alias that appears between recording and the first submission. */
static void
check_alias_before_submit(const struct shape *s)
{
   VkCommandBuffer cbs[MAX_CBS];
   record(s, cbs);
   const unsigned sites = count_sites(s, cbs, false);
   hk_device_alias_get(hk, 1, HK_ALIAS_CAUSE_SPARSE);
   CHECK(count_sites(s, cbs, true) == sites);
   submit(s, cbs);
   struct packet p = take_packet();
   check_packet(s, cbs, &p, true);
   free(p.words);
   hk_device_alias_put(hk, 1);
   vk.FreeCommandBuffers(dev, pool, s->cbs, cbs);
}

/* A recording with many unpatched alias sites stays unpacked until an alias
 * patches it; once patched, its barriers are already strong so packing runs. */
static void
check_unpatched_site_cap(const struct shape *s)
{
   VkCommandBuffer cbs[MAX_CBS];
   record(s, cbs);
   const unsigned sites = count_sites(s, cbs, false);
   CHECK(sites > s->cbs * HK_PACK_MAX_UNPATCHED_ALIAS_SITES);

   submit(s, cbs);
   CHECK(packet_count == 0);
   CHECK(count_sites(s, cbs, false) == sites);

   hk_device_alias_get(hk, 1, HK_ALIAS_CAUSE_SPARSE);
   CHECK(count_sites(s, cbs, true) == sites);
   submit(s, cbs);
   struct packet during = take_packet();
   check_packet(s, cbs, &during, true);

   hk_device_alias_put(hk, 1);
   submit(s, cbs);
   struct packet after = take_packet();
   CHECK(same_packet(&during, &after));
   free(during.words);
   free(after.words);
   vk.FreeCommandBuffers(dev, pool, s->cbs, cbs);
}

static void
run(VkPhysicalDevice pdev, enum rule rule)
{
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   static const char *const extensions[] = {
      VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = rule == RULE_RESOURCE ? 1 : 0,
      .ppEnabledExtensionNames = extensions,
   };
   VK(vk.CreateDevice(pdev, &dci, NULL, &dev));
#define X(name)                                                                \
   vk.name = (PFN_vk##name)vk.GetDeviceProcAddr(dev, "vk" #name);              \
   CHECK(vk.name);
   DEVICE_FUNCTIONS(X)
#undef X
   hk = hk_device_from_handle(dev);
   CHECK(hk_va_tagged_caches(hk->dev.chip));
   CHECK(hk->host_alias.dynamic == (rule == RULE_RESOURCE));
   CHECK(!hk->may_alias_memory && !hk_cdm_alias_scope(hk));
   if (rule == RULE_RESOURCE)
      CHECK(hk->host_alias.flush_word == flush_word(true));
   /* These chips decide per resource, so take the other rule by hand. */
   hk->may_alias_memory = rule == RULE_DEVICE;
   vk.GetDeviceQueue(dev, 0, 0, &queue);

   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = SLOTS * LANES * sizeof(uint32_t),
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VkBuffer buffer;
   VK(vk.CreateBuffer(dev, &bci, NULL, &buffer));
   VkMemoryRequirements reqs;
   vk.GetBufferMemoryRequirements(dev, buffer, &reqs);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = ffs(reqs.memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   VK(vk.AllocateMemory(dev, &mai, NULL, &memory));
   VK(vk.BindBufferMemory(dev, buffer, memory, 0));

   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo slci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayout set_layout;
   VK(vk.CreateDescriptorSetLayout(dev, &slci, NULL, &set_layout));
   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool descriptors;
   VK(vk.CreateDescriptorPool(dev, &dpci, NULL, &descriptors));
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = descriptors,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   VK(vk.AllocateDescriptorSets(dev, &dsai, &set));
   const VkDescriptorBufferInfo buffer_info = {buffer, 0, VK_WHOLE_SIZE};
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &buffer_info,
   };
   vk.UpdateDescriptorSets(dev, 1, &write, 0, NULL);

   const VkPushConstantRange range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = 16,
   };
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &range,
   };
   VK(vk.CreatePipelineLayout(dev, &plci, NULL, &layout));
   const VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(packtest_mix),
      .pCode = packtest_mix,
   };
   VkShaderModule module;
   VK(vk.CreateShaderModule(dev, &smci, NULL, &module));
   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = module,
                .pName = "main"},
      .layout = layout,
   };
   VK(vk.CreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipeline));
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VK(vk.CreateCommandPool(dev, &pool_info, NULL, &pool));

   for (unsigned i = 0; i < ARRAY_SIZE(shapes); ++i) {
      char name[64];
      static const char *const rules[] = {
         [RULE_NONE] = "no alias",
         [RULE_RESOURCE] = "per resource",
         [RULE_DEVICE] = "per device",
      };
      snprintf(name, sizeof(name), "%s, %s", rules[rule], shapes[i].name);
      context = name;
      drop_packets();
      if (rule == RULE_RESOURCE) {
         check_late_alias(&shapes[i]);
         check_alias_before_submit(&shapes[i]);
         /* Recorded while the alias exists. */
         hk_device_alias_get(hk, 1, HK_ALIAS_CAUSE_SPARSE);
         check_static(&shapes[i], true);
         hk_device_alias_put(hk, 1);
      } else {
         check_static(&shapes[i], rule == RULE_DEVICE);
      }
      printf("ok   %s\n", name);
      context = "cleanup";
   }

   {
      static const struct shape dense = {"2x128", 2, 128, false};
      char name[64];
      snprintf(name, sizeof(name), "%s, %s",
               rule == RULE_NONE ? "no alias"
               : rule == RULE_RESOURCE ? "per resource" : "per device",
               dense.name);
      context = name;
      drop_packets();
      if (rule == RULE_RESOURCE) {
         check_unpatched_site_cap(&dense);
         hk_device_alias_get(hk, 1, HK_ALIAS_CAUSE_SPARSE);
         check_static(&dense, true);
         hk_device_alias_put(hk, 1);
      } else {
         check_static(&dense, rule == RULE_DEVICE);
      }
      printf("ok   %s\n", name);
      context = "cleanup";
   }

   hk->may_alias_memory = false;
   vk.DestroyCommandPool(dev, pool, NULL);
   vk.DestroyPipeline(dev, pipeline, NULL);
   vk.DestroyShaderModule(dev, module, NULL);
   vk.DestroyPipelineLayout(dev, layout, NULL);
   vk.DestroyDescriptorPool(dev, descriptors, NULL);
   vk.DestroyDescriptorSetLayout(dev, set_layout, NULL);
   vk.DestroyBuffer(dev, buffer, NULL);
   vk.FreeMemory(dev, memory, NULL);
   vk.DestroyDevice(dev, NULL);
}

int
main(void)
{
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   VK(create_instance(&ici, NULL, &instance));
#define X(name)                                                                \
   vk.name = (PFN_vk##name)vk_icdGetInstanceProcAddr(instance, "vk" #name);    \
   CHECK(vk.name);
   INSTANCE_FUNCTIONS(X)
#undef X
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(vk.EnumeratePhysicalDevices(instance, &count, &pdev) >= VK_SUCCESS &&
         count == 1);
   VkPhysicalDeviceProperties props;
   vk.GetPhysicalDeviceProperties(pdev, &props);
   printf("%s\n", props.deviceName);

   run(pdev, RULE_NONE);
   run(pdev, RULE_RESOURCE);
   run(pdev, RULE_DEVICE);
   vk.DestroyInstance(instance, NULL);
   return 0;
}
