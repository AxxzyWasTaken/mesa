/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The strong flush between writing a descriptor buffer and a dispatch that
 * fetches from it, when the dependency between them is a chain through
 * graphics stages, or names only compute and transfer work (run under the
 * no-op DRM shim, one run per chip).
 *
 * A shader that uses only buffers may run behind transfers or dispatches with
 * no strong flush, because its loads are coherent with their stores. The
 * fetch of its descriptors is not. Record the barriers through the API and
 * count the flushes from the write to the dispatch.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"

#undef NDEBUG
#include <assert.h>
#include <inttypes.h>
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

/* layout(set = 0, binding = 0) buffer B { uint v[]; } b;
 * void main() { b.v[0] = b.v[1]; } */
static const uint32_t copy_word[] = {
   0x07230203, 0x00010000, 0x0008000b, 0x00000015, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0005000f, 0x00000005,
   0x00000004, 0x6e69616d, 0x00000000, 0x00060010, 0x00000004, 0x00000011,
   0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000007, 0x00000006,
   0x00000004, 0x00030047, 0x00000008, 0x00000003, 0x00050048, 0x00000008,
   0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000000a, 0x00000021,
   0x00000000, 0x00040047, 0x0000000a, 0x00000022, 0x00000000, 0x00040047,
   0x00000014, 0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021,
   0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
   0x0003001d, 0x00000007, 0x00000006, 0x0003001e, 0x00000008, 0x00000007,
   0x00040020, 0x00000009, 0x00000002, 0x00000008, 0x0004003b, 0x00000009,
   0x0000000a, 0x00000002, 0x00040015, 0x0000000b, 0x00000020, 0x00000001,
   0x0004002b, 0x0000000b, 0x0000000c, 0x00000000, 0x0004002b, 0x0000000b,
   0x0000000d, 0x00000001, 0x00040020, 0x0000000e, 0x00000002, 0x00000006,
   0x00040017, 0x00000012, 0x00000006, 0x00000003, 0x0004002b, 0x00000006,
   0x00000013, 0x00000001, 0x0006002c, 0x00000012, 0x00000014, 0x00000013,
   0x00000013, 0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
   0x00000003, 0x000200f8, 0x00000005, 0x00060041, 0x0000000e, 0x0000000f,
   0x0000000a, 0x0000000c, 0x0000000d, 0x0004003d, 0x00000006, 0x00000010,
   0x0000000f, 0x00060041, 0x0000000e, 0x00000011, 0x0000000a, 0x0000000c,
   0x0000000c, 0x0003003e, 0x00000011, 0x00000010, 0x000100fd, 0x00010038,
};

#define STAGE(name)  VK_PIPELINE_STAGE_2_##name##_BIT
#define ACCESS(name) VK_ACCESS_2_##name
#define DESCRIPTOR_READ ACCESS(DESCRIPTOR_BUFFER_READ_BIT_EXT)
#define STORAGE_READ    ACCESS(SHADER_STORAGE_READ_BIT)

static VkBuffer staging, descriptors;
static VkImage textures[2];
static VkDeviceMemory memory[4];
static unsigned nr_memory;
static VkDescriptorSetLayout set;
static VkPipelineLayout layout;
static VkPipeline pipeline;
static VkCommandPool pool;
static bool failed;

/* The case being recorded. */
static const char *case_name;
static VkCommandBuffer cb;
static unsigned flushes_before;

static unsigned
flushes(void)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   unsigned n = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM)
         n += cs->stats.flushes;
   }
   return n;
}

static void
dispatch(void)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   PROC(CmdDispatch)(cb, 1, 1, 1);
}

static void
begin(const char *name)
{
   case_name = name;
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

   const VkBufferDeviceAddressInfo address = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = descriptors,
   };
   const VkDescriptorBufferBindingInfoEXT binding = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
      .address = PROC(GetBufferDeviceAddress)(device, &address),
      .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
   };
   PROC(CmdBindDescriptorBuffersEXT)(cb, 1, &binding);
   PROC(CmdSetDescriptorBufferOffsetsEXT)
   (cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &(uint32_t){0},
    &(VkDeviceSize){0});
}

/* The descriptors were just written: count the flushes from here. */
static void
written(void)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   hk_copy_pending_drain(cmd);
   flushes_before = flushes();
}

static void
copy_buffer(void)
{
   const VkBufferCopy region = {.size = 64};
   PROC(CmdCopyBuffer)(cb, staging, descriptors, 1, &region);
}

static void
copy_descriptors(void)
{
   copy_buffer();
   written();
}

/* Dispatch the shader, end the command buffer and return the flushes. */
static unsigned
finish(void)
{
   dispatch();
   const unsigned n = flushes() - flushes_before;
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   return n;
}

static void
report(bool ok, unsigned n, unsigned expected)
{
   printf("%s %-52s %u flushes, expected %u\n", ok ? "ok  " : "FAIL",
          case_name, n, expected);
   failed |= !ok;
}

/* End the case. expected is what a chip with weak records between launches
 * records. The dual-die M5 flushes no less. */
static void
end(unsigned expected)
{
   const unsigned n = finish();
   report(agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) ? n == expected
                                                     : n >= expected,
          n, expected);
}

/* End a case in which the dual-die M5 records a number of its own. */
static void
end_exact(unsigned weak, unsigned dual_die)
{
   const unsigned expected =
      agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) ? weak : dual_die;
   const unsigned n = finish();
   report(n == expected, n, expected);
}

static void
barriers(unsigned count, const VkMemoryBarrier2 *entries,
         const VkImageMemoryBarrier2 *image)
{
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = count,
      .pMemoryBarriers = entries,
      .imageMemoryBarrierCount = image ? 1 : 0,
      .pImageMemoryBarriers = image,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

#define MEMORY(src_stage, src_access, dst_stage, dst_access)                   \
   (VkMemoryBarrier2)                                                          \
   {                                                                           \
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,                             \
      .srcStageMask = src_stage, .srcAccessMask = src_access,                  \
      .dstStageMask = dst_stage, .dstAccessMask = dst_access,                  \
   }

static void
barrier(VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
        VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
{
   barriers(1, &MEMORY(src_stage, src_access, dst_stage, dst_access), NULL);
}

/* The same for the descriptor buffer only. */
static void
buffer_barrier(VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
               VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
{
   const VkBufferMemoryBarrier2 entry = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = descriptors,
      .size = VK_WHOLE_SIZE,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &entry,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

/* An image barrier for texture i. */
static VkImageMemoryBarrier2
texture_barrier(unsigned i, bool uploaded)
{
   return (VkImageMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = uploaded ? STAGE(COPY) : VK_PIPELINE_STAGE_2_NONE,
      .srcAccessMask = uploaded ? ACCESS(TRANSFER_WRITE_BIT) : 0,
      .dstStageMask = uploaded ? STAGE(FRAGMENT_SHADER) : STAGE(COPY),
      .dstAccessMask = uploaded ? ACCESS(SHADER_SAMPLED_READ_BIT)
                                : ACCESS(TRANSFER_WRITE_BIT),
      .oldLayout = uploaded ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                            : VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = uploaded ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                            : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .image = textures[i],
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
}

static void
upload_texture(unsigned i)
{
   const VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {64, 64, 1},
   };
   PROC(CmdCopyBufferToImage)
   (cb, staging, textures[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}

/* Upload texture 0 and copy the descriptors, make both visible to the
 * fragment shader, then upload texture next with its old contents discarded:
 * another texture, or the same one again. */
static void
check_upload_between(const char *name, unsigned next)
{
   begin(name);
   barriers(0, NULL, &(VkImageMemoryBarrier2[]){texture_barrier(0, false)}[0]);
   upload_texture(0);
   copy_descriptors();
   barriers(1,
            &MEMORY(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT),
                    STAGE(FRAGMENT_SHADER), STORAGE_READ),
            &(VkImageMemoryBarrier2[]){texture_barrier(0, true)}[0]);
   barriers(1, &MEMORY(STAGE(FRAGMENT_SHADER), 0, STAGE(COPY), 0),
            &(VkImageMemoryBarrier2[]){texture_barrier(next, false)}[0]);
   upload_texture(next);
   barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(1);
}

/* Copies and dispatches in one compute stream, with barriers that start at
 * graphics stages. */
#define COPIES 16

/* A copy that compute work and the graphics stage dst wait for is not in the
 * first scope of a barrier that starts at an earlier stage, src. */
static void
check_copies_behind(const char *name, VkPipelineStageFlags2 dst,
                    VkPipelineStageFlags2 src)
{
   begin(name);
   for (unsigned i = 0; i < COPIES; ++i) {
      if (i) {
         dispatch();
         copy_buffer();
      } else {
         copy_descriptors();
      }
      barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT),
              dst | STAGE(COMPUTE_SHADER), STORAGE_READ);
      barrier(src, 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   }
   end(0);
}

/* Nor does it become so because the stage waited for an old copy, which has
 * long been flushed. */
static void
check_copies_after_flushed(const char *name, VkPipelineStageFlags2 old)
{
   begin(name);
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), old, STORAGE_READ);
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(COMPUTE_SHADER),
           DESCRIPTOR_READ);
   for (unsigned i = 0; i < COPIES; ++i) {
      dispatch();
      barrier(STAGE(COMPUTE_SHADER), 0, STAGE(COPY), 0);
      copy_buffer();
      barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT),
              STAGE(FRAGMENT_SHADER) | STAGE(COMPUTE_SHADER), STORAGE_READ);
      barrier(STAGE(VERTEX_SHADER), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   }
   end(1);
}

/* Fragment work waits for an old copy, but for none of the later ones. What
 * the old copy still owes is flushed once: by the barrier that reads it, or by
 * the first one that continues the chain. */
static void
check_copies_after_chain(const char *name, bool flushed)
{
   begin(name);
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT),
           STAGE(FRAGMENT_SHADER) | STAGE(COMPUTE_SHADER), STORAGE_READ);
   if (flushed)
      barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(COMPUTE_SHADER),
              DESCRIPTOR_READ);
   for (unsigned i = 0; i < COPIES; ++i) {
      dispatch();
      barrier(STAGE(COMPUTE_SHADER), 0, STAGE(COPY), 0);
      copy_buffer();
      barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(COMPUTE_SHADER),
              STORAGE_READ);
      barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(COMPUTE_SHADER),
              DESCRIPTOR_READ);
   }
   end(1);
}

/* Each copy starts a chain of its own. */
static void
check_chained_copies(void)
{
   begin("16 x copy, fragment, compute");
   for (unsigned i = 0; i < COPIES; ++i) {
      if (i) {
         dispatch();
         copy_buffer();
      } else {
         copy_descriptors();
      }
      barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(FRAGMENT_SHADER),
              STORAGE_READ);
      barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(COMPUTE_SHADER),
              DESCRIPTOR_READ);
   }
   end(COPIES);
}

/* A chain through dst and src: the stages the copy is made visible to, and
 * those the barrier to compute work starts at. */
static void
check_chain(const char *name, VkPipelineStageFlags2 dst, VkAccessFlags2 access,
            VkPipelineStageFlags2 src)
{
   begin(name);
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), dst, access);
   barrier(src, 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(1);
}

/* The descriptors are written by a dispatch. The driver relies on its ordering
 * record for storage loads, also on the one with memory scope of the dual-die
 * M5, but not for the fetch of descriptors. */
static void
check_dispatch_written(void)
{
   const VkAccessFlags2 storage_write = ACCESS(SHADER_STORAGE_WRITE_BIT);
   const VkAccessFlags2 fetches[] = {DESCRIPTOR_READ, ACCESS(MEMORY_READ_BIT)};
   const char *const names[][4] = {
      {"dispatch, compute", "dispatch, compute (buffer)",
       "dispatch, compute (storage), compute", "dispatch, compute or copy"},
      {"dispatch, compute (MEMORY_READ)",
       "dispatch, compute (buffer, MEMORY_READ)",
       "dispatch, compute (storage), compute (MEMORY_READ)",
       "dispatch, compute or copy (MEMORY_READ)"},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(fetches); ++i) {
      begin(names[i][0]);
      dispatch();
      written();
      barrier(STAGE(COMPUTE_SHADER), storage_write, STAGE(COMPUTE_SHADER),
              fetches[i]);
      end_exact(1, 1);

      begin(names[i][1]);
      dispatch();
      written();
      buffer_barrier(STAGE(COMPUTE_SHADER), storage_write,
                     STAGE(COMPUTE_SHADER), fetches[i]);
      end_exact(1, 1);

      /* The first barrier makes the write available, the second one makes it
       * visible to the fetch. */
      begin(names[i][2]);
      dispatch();
      written();
      barrier(STAGE(COMPUTE_SHADER), storage_write, STAGE(COMPUTE_SHADER),
              STORAGE_READ);
      dispatch();
      barrier(STAGE(COMPUTE_SHADER), 0, STAGE(COMPUTE_SHADER), fetches[i]);
      end_exact(1, 1);

      begin(names[i][3]);
      dispatch();
      written();
      barrier(STAGE(COMPUTE_SHADER), storage_write,
              STAGE(COMPUTE_SHADER) | STAGE(COPY),
              fetches[i] | ACCESS(TRANSFER_READ_BIT));
      end_exact(1, 1);
   }

   /* Nothing here is made visible to a fetch. */
   begin("16 x dispatch, compute (storage)");
   dispatch();
   written();
   for (unsigned i = 0; i < 16; ++i) {
      barrier(STAGE(COMPUTE_SHADER), storage_write, STAGE(COMPUTE_SHADER),
              STORAGE_READ | storage_write);
      dispatch();
   }
   end_exact(0, 0);

   /* Each barrier of a call counts by itself: only the copy may read anything,
    * and it fetches no descriptors. Single-die pure-SSBO chips (which only arm
    * pending_memory_read_flush when MEMORY_READ covers compute stages) and the
    * dual-die M5 both keep their record there. */
   begin("dispatch, copy (MEMORY_READ) and compute (storage)");
   dispatch();
   written();
   barriers(2,
            (VkMemoryBarrier2[]){
               MEMORY(STAGE(COMPUTE_SHADER), storage_write, STAGE(COPY),
                      ACCESS(MEMORY_READ_BIT)),
               MEMORY(STAGE(COMPUTE_SHADER), storage_write,
                      STAGE(COMPUTE_SHADER), STORAGE_READ),
            },
            NULL);
   end_exact(0, 0);
}

/* A barrier between compute and transfer work in check_sequences(). */
struct link {
   VkPipelineStageFlags2 src_stage, dst_stage;
   VkAccessFlags2 src_access, dst_access;
};

#define SEQUENCE_LINKS (3 * 2 * 3 * 4)

static struct link
sequence_link(unsigned i)
{
   const VkPipelineStageFlags2 stages[] = {
      STAGE(COMPUTE_SHADER),
      STAGE(COPY),
      STAGE(COMPUTE_SHADER) | STAGE(COPY),
   };
   const VkPipelineStageFlags2 src = stages[i % 3], dst = stages[i / 6 % 3];
   const bool src_writes = i / 3 % 2;
   const bool comp = dst & STAGE(COMPUTE_SHADER), copy = dst & STAGE(COPY);
   const VkAccessFlags2 reads[] = {
      0,
      (comp ? STORAGE_READ : 0) | (copy ? ACCESS(TRANSFER_READ_BIT) : 0),
      (comp ? DESCRIPTOR_READ : 0) | (copy ? ACCESS(TRANSFER_READ_BIT) : 0),
      ACCESS(MEMORY_READ_BIT),
   };
   VkAccessFlags2 writes = 0;
   if (src & STAGE(COMPUTE_SHADER))
      writes |= ACCESS(SHADER_STORAGE_WRITE_BIT);
   if (src & STAGE(COPY))
      writes |= ACCESS(TRANSFER_WRITE_BIT);

   return (struct link){
      .src_stage = src,
      .src_access = src_writes ? writes : 0,
      .dst_stage = dst,
      .dst_access = reads[i / 18],
   };
}

/* Whether two barriers make a write visible to the fetch of descriptors by
 * compute work. One makes it available: it names the write. That one, or a
 * later one that starts at a stage it reached, makes it visible. */
static bool
sequence_reaches_fetch(VkPipelineStageFlags2 stage, VkAccessFlags2 access,
                       const struct link links[2])
{
   VkPipelineStageFlags2 reached = 0;
   for (unsigned i = 0; i < 2; ++i) {
      const struct link *l = &links[i];
      const bool names_write =
         (l->src_stage & stage) && (l->src_access & access);
      if (!names_write && !(l->src_stage & reached))
         continue;

      if ((l->dst_stage & STAGE(COMPUTE_SHADER)) &&
          (l->dst_access & (DESCRIPTOR_READ | ACCESS(MEMORY_READ_BIT))))
         return true;
      reached |= l->dst_stage;
   }
   return false;
}

/* Every sequence of two memory or buffer barriers between compute and transfer
 * work: where it makes the descriptors visible to the dispatch, there is a
 * flush, whatever the chip. */
static void
check_sequences(bool copied, bool buffers)
{
   const VkPipelineStageFlags2 stage =
      copied ? STAGE(COPY) : STAGE(COMPUTE_SHADER);
   const VkAccessFlags2 access =
      copied ? ACCESS(TRANSFER_WRITE_BIT) : ACCESS(SHADER_STORAGE_WRITE_BIT);
   unsigned count = 0, missed = 0;

   for (unsigned i = 0; i < SEQUENCE_LINKS * SEQUENCE_LINKS; ++i) {
      const struct link links[2] = {
         sequence_link(i / SEQUENCE_LINKS),
         sequence_link(i % SEQUENCE_LINKS),
      };
      if (!sequence_reaches_fetch(stage, access, links))
         continue;

      begin("sequence");
      if (copied) {
         copy_descriptors();
      } else {
         dispatch();
         written();
      }
      for (unsigned l = 0; l < 2; ++l) {
         (buffers ? buffer_barrier : barrier)(
            links[l].src_stage, links[l].src_access, links[l].dst_stage,
            links[l].dst_access);
      }
      count++;
      if (finish() == 0 && missed++ < 4) {
         for (unsigned l = 0; l < 2; ++l) {
            printf("     missed: %" PRIx64 "/%" PRIx64 " -> %" PRIx64
                   "/%" PRIx64 "\n",
                   links[l].src_stage, links[l].src_access, links[l].dst_stage,
                   links[l].dst_access);
         }
      }
   }

   CHECK(count > 0);
   printf("%s %s, 2 %s barriers: %u of %u sequences without a flush\n",
          missed ? "FAIL" : "ok  ", copied ? "copy" : "dispatch",
          buffers ? "buffer" : "memory", missed, count);
   failed |= missed != 0;
}

static void
check_all(void)
{
   /* The dependencies that name compute work directly. */
   begin("copy, compute");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(COMPUTE_SHADER),
           DESCRIPTOR_READ);
   end(1);

   begin("copy, compute, compute");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(COMPUTE_SHADER),
           STORAGE_READ);
   barrier(STAGE(COMPUTE_SHADER), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(1);

   check_dispatch_written();
   for (unsigned i = 0; i < 4; ++i)
      check_sequences(i & 1, i & 2);

   /* Chains through graphics stages. */
   begin("copy, fragment, compute");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(FRAGMENT_SHADER),
           STORAGE_READ);
   barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(1);

   begin("copy, fragment, compute (MEMORY_READ)");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(FRAGMENT_SHADER),
           STORAGE_READ);
   barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(COMPUTE_SHADER),
           ACCESS(MEMORY_READ_BIT));
   end(1);

   begin("copy, vertex, fragment, compute");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(VERTEX_SHADER),
           STORAGE_READ);
   barrier(STAGE(VERTEX_SHADER), 0, STAGE(FRAGMENT_SHADER), STORAGE_READ);
   barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(1);

   begin("copy, fragment, vertex, compute");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(FRAGMENT_SHADER),
           STORAGE_READ);
   barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(VERTEX_SHADER), STORAGE_READ);
   barrier(STAGE(VERTEX_SHADER), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(1);

   check_chain("copy, vertex, compute", STAGE(VERTEX_SHADER), STORAGE_READ,
               STAGE(VERTEX_SHADER));
   check_chain("copy, vertex (uniform), compute", STAGE(VERTEX_SHADER),
               ACCESS(UNIFORM_READ_BIT), STAGE(VERTEX_SHADER));
   check_chain("copy, vertex input, compute", STAGE(VERTEX_ATTRIBUTE_INPUT),
               ACCESS(VERTEX_ATTRIBUTE_READ_BIT), STAGE(VERTEX_INPUT));
   check_chain("copy, vertex, fragment stage, compute", STAGE(VERTEX_SHADER),
               STORAGE_READ, STAGE(FRAGMENT_SHADER));
   check_chain("copy, vertex input, vertex stage, compute",
               STAGE(VERTEX_ATTRIBUTE_INPUT), ACCESS(VERTEX_ATTRIBUTE_READ_BIT),
               STAGE(VERTEX_SHADER));
   check_chain("copy, indirect draw, vertex input stage, compute",
               STAGE(DRAW_INDIRECT), ACCESS(INDIRECT_COMMAND_READ_BIT),
               STAGE(VERTEX_INPUT));
   check_chain("copy, graphics, vertex input stage, compute",
               STAGE(ALL_GRAPHICS), STORAGE_READ, STAGE(VERTEX_INPUT));
   check_chain("copy, graphics, vertex stage, compute", STAGE(ALL_GRAPHICS),
               STORAGE_READ, STAGE(VERTEX_SHADER));
   check_chain("copy, fragment, vertex or fragment, compute",
               STAGE(FRAGMENT_SHADER) | STAGE(COMPUTE_SHADER), STORAGE_READ,
               STAGE(VERTEX_SHADER) | STAGE(FRAGMENT_SHADER));
   check_chained_copies();

   /* A chain that goes on to an earlier stage than the first one it reached,
    * with a memory barrier or an image barrier. */
   begin("copy, fragment, vertex input, compute");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(FRAGMENT_SHADER),
           STORAGE_READ);
   barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(VERTEX_ATTRIBUTE_INPUT),
           ACCESS(VERTEX_ATTRIBUTE_READ_BIT));
   barrier(STAGE(VERTEX_INPUT), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(1);

   begin("copy, fragment, vertex (image), compute");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(FRAGMENT_SHADER),
           STORAGE_READ);
   barriers(0, NULL,
            &(VkImageMemoryBarrier2){
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = STAGE(FRAGMENT_SHADER),
               .dstStageMask = STAGE(VERTEX_SHADER),
               .dstAccessMask = ACCESS(SHADER_SAMPLED_READ_BIT),
               .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               .image = textures[1],
               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            });
   barrier(STAGE(VERTEX_SHADER), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(1);

   begin("copy, fragment, dispatch, compute");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT),
           STAGE(FRAGMENT_SHADER) | STAGE(COMPUTE_SHADER), STORAGE_READ);
   dispatch();
   barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(1);

   begin("dispatch, fragment, compute");
   dispatch();
   written();
   barrier(STAGE(COMPUTE_SHADER), ACCESS(SHADER_STORAGE_WRITE_BIT),
           STAGE(COMPUTE_SHADER) | STAGE(FRAGMENT_SHADER), STORAGE_READ);
   barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(1);

   check_upload_between("copy, fragment, other upload, compute", 1);
   check_upload_between("copy, fragment, same upload, compute", 0);

   /* Storage loads need no flush, whatever the chain. */
   begin("copy, fragment, compute (storage)");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(FRAGMENT_SHADER),
           STORAGE_READ);
   barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(COMPUTE_SHADER), STORAGE_READ);
   end(0);

   /* Two barriers that share no stage form no chain. */
   begin("copy, compute (storage); vertex, compute");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(COMPUTE_SHADER),
           STORAGE_READ);
   barrier(STAGE(VERTEX_SHADER), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(0);

   check_copies_behind("16 x copy, fragment; vertex, compute",
                       STAGE(FRAGMENT_SHADER), STAGE(VERTEX_SHADER));
   check_copies_behind("16 x copy, vertex; vertex input, compute",
                       STAGE(VERTEX_SHADER), STAGE(VERTEX_INPUT));
   check_copies_after_flushed("vertex; 16 x copy, fragment; vertex, compute",
                              STAGE(VERTEX_SHADER));
   check_copies_after_flushed("graphics; 16 x copy, fragment; vertex, compute",
                              STAGE(ALL_GRAPHICS));
   check_copies_after_chain("chain; 16 x copy, compute; fragment, compute",
                            false);
   check_copies_after_chain("flushed; 16 x copy, compute; fragment, compute",
                            true);

   /* The barriers of one call do not continue each other. */
   begin("copy, fragment and fragment, vertex; vertex, compute");
   copy_descriptors();
   barriers(2,
            (VkMemoryBarrier2[]){
               MEMORY(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT),
                      STAGE(FRAGMENT_SHADER) | STAGE(COMPUTE_SHADER),
                      STORAGE_READ),
               MEMORY(STAGE(FRAGMENT_SHADER), 0, STAGE(VERTEX_SHADER),
                      STORAGE_READ),
            },
            NULL);
   barrier(STAGE(VERTEX_SHADER), 0, STAGE(COMPUTE_SHADER), DESCRIPTOR_READ);
   end(0);

   /* Each barrier of a call counts by itself: only the fragment shader reads
    * anything here. */
   begin("copy, fragment, fragment and compute");
   copy_descriptors();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE_BIT), STAGE(FRAGMENT_SHADER),
           STORAGE_READ);
   barriers(2,
            (VkMemoryBarrier2[]){
               MEMORY(STAGE(FRAGMENT_SHADER), 0, STAGE(FRAGMENT_SHADER),
                      DESCRIPTOR_READ),
               MEMORY(STAGE(FRAGMENT_SHADER), 0, STAGE(COMPUTE_SHADER),
                      STORAGE_READ),
            },
            NULL);
   end(0);
}

static VkDeviceMemory
allocate(const VkMemoryRequirements *req)
{
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   CHECK(nr_memory < ARRAY_SIZE(memory));
   VkDeviceMemory *mem = &memory[nr_memory++];
   CHECK(PROC(AllocateMemory)(device, &info, NULL, mem) == VK_SUCCESS);
   return *mem;
}

static VkBuffer
create_buffer(VkBufferUsageFlags usage)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536,
      .usage = usage,
   };
   VkBuffer buffer;
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   CHECK(PROC(BindBufferMemory)(device, buffer, allocate(&req), 0) ==
         VK_SUCCESS);
   return buffer;
}

static VkImage
create_texture(void)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage image;
   CHECK(PROC(CreateImage)(device, &info, NULL, &image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, image, &req);
   CHECK(PROC(BindImageMemory)(device, image, allocate(&req), 0) == VK_SUCCESS);
   return image;
}

static void
create_pipeline(void)
{
   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_info, NULL, &set) ==
         VK_SUCCESS);
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(copy_word),
      .pCode = copy_word,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &module_info, NULL, &module) ==
         VK_SUCCESS);
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = module,
            .pName = "main",
         },
      .layout = layout,
   };
   CHECK(PROC(CreateComputePipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                      &pipeline) == VK_SUCCESS);
   PROC(DestroyShaderModule)(device, module, NULL);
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

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceDescriptorBufferFeaturesEXT descriptor_buffer = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
      .descriptorBuffer = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &descriptor_buffer,
      .synchronization2 = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .bufferDeviceAddress = VK_TRUE,
   };
   const char *extension = VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME;
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = &extension,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) == VK_SUCCESS);
   staging = create_buffer(VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
   descriptors =
      create_buffer(VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                    VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT);
   for (unsigned i = 0; i < ARRAY_SIZE(textures); ++i)
      textures[i] = create_texture();
   create_pipeline();
   printf("%s\n", agx_chip_name(dev->dev.chip));
   check_all();

   PROC(DestroyPipeline)(device, pipeline, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set, NULL);
   PROC(DestroyBuffer)(device, staging, NULL);
   PROC(DestroyBuffer)(device, descriptors, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(textures); ++i)
      PROC(DestroyImage)(device, textures[i], NULL);
   for (unsigned i = 0; i < nr_memory; ++i)
      PROC(FreeMemory)(device, memory[i], NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
