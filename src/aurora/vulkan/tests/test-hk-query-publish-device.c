/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The flush before a store that tells the host to read earlier results (run
 * under the no-op DRM shim, one run per chip).
 *
 * vkGetQueryPoolResults() and vkGetEventStatus() may look at a query's
 * availability or an event while the submission is still running. The
 * results are then only visible if the flush recorded right before that
 * store has memory scope, on the chips whose strong flush has such a form.
 * Record every kind of query and an event through the API, and look at the
 * record that ends the stream at the moment the store is recorded.
 *
 * The flush only covers the stream it is in: also check that the store of a
 * transform feedback query is in the stream of the geometry helpers that
 * write its counters, or in one that waits for their render. And if a query
 * is reset and used again, check that the reset is between the two stores.
 *
 * Copies of timestamps are recorded the same way, to check which ones the host
 * may run and which ones can read other queries (struct hk_stamp_redirect).
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_event.h"
#include "hk_physical_device.h"
#include "hk_query_pool.h"
#include "libagx_shaders.h"

#undef NDEBUG
#include <assert.h>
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

/* The addresses whose stores the current case watches. */
static uint64_t watch_lo, watch_hi;
static unsigned stores, unpublished;
static const char *case_name;

/* The stream of the last watched store, and the last render and the last
 * compute stream it waits for. A wait covers all streams of a kind before. */
static const struct hk_cs *store_cs;
static uint32_t store_after[HK_SYNC_NUM_SQ];

/* The number of the stream of the first watched store. */
static uint32_t first_store_seq;

/* The last parameters uploaded, which name the targets of a batch of stores
 * (hk_dispatch_imm_writes()). */
static struct {
   uint64_t gpu;
   uint32_t size;
   uint8_t data[4096];
} upload;

static bool
watched(uint64_t address)
{
   return address >= watch_lo && address < watch_hi;
}

static bool
memory_scope_form(void)
{
   return hk_cdm_memory_scope_form(dev);
}

/* A watched store is about to be recorded in cs. */
static void
check_store(const struct hk_cs *cs)
{
   CHECK(cs && cs->type == HK_CS_CDM);
   if (!stores++)
      first_store_seq = cs->sync.seq;
   store_cs = cs;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const struct hk_cs *cut = cs->sync.dep[sq].cut;
      store_after[sq] = cut ? cut->sync.seq : 0;
   }

   uint8_t want[AGX3_CDM_BARRIER_SIZE], plain[AGX3_CDM_BARRIER_SIZE];
   uint32_t have;
   memcpy(&have, (const uint8_t *)cs->current - sizeof(have), sizeof(have));
   if (agx_chip_is_agx2(dev->dev.chip)) {
      CHECK(cs->current == cs->strong_flush_end);
      return;
   }

   CHECK(hk_cdm_pack_visibility_flush(dev, true, want));
   CHECK(hk_cdm_pack_visibility_flush(dev, false, plain));
   CHECK(memory_scope_form() == !!memcmp(want, plain, sizeof(want)));
   uint32_t want_word;
   static_assert(sizeof(want_word) == sizeof(want), "one word");
   memcpy(&want_word, want, sizeof(want));
   const bool ok = cs->current == cs->strong_flush_end && have == want_word &&
                   (!memory_scope_form() || cs->current == cs->memory_flush_end);
   if (!ok) {
      unpublished++;
      fprintf(stderr, "  %s: the store follows 0x%08x, expected 0x%08x\n",
              case_name, have, want_word);
   }
}

void __real_hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd,
                                   struct hk_cs **target, uint64_t address,
                                   uint64_t size, uint32_t value);
void __wrap_hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd,
                                   struct hk_cs **target, uint64_t address,
                                   uint64_t size, uint32_t value);
void
__wrap_hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                              uint64_t address, uint64_t size, uint32_t value)
{
   if (watched(address))
      check_store(*target);
   __real_hk_g17p_meta_fill_addr(cmd, target, address, size, value);
}

uint64_t __real_hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                               uint32_t size, uint32_t alignment);
uint64_t __wrap_hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                               uint32_t size, uint32_t alignment);
uint64_t
__wrap_hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                      uint32_t size, uint32_t alignment)
{
   upload.gpu = __real_hk_pool_upload(cmd, data, size, alignment);
   upload.size = MIN2(size, sizeof(upload.data));
   memcpy(upload.data, data, upload.size);
   return upload.gpu;
}

void __real_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   const struct hk_cs *cs = barrier & AGX_POSTGFX  ? cmd->current_cs.post_gfx
                            : barrier & AGX_PREGFX ? cmd->current_cs.pre_gfx
                                                   : cmd->current_cs.cs;
   uint64_t address;
   if (idx == LIBAGX_WRITE_U32) {
      memcpy(&address, data, sizeof(address));
      if (watched(address))
         check_store(cs);
   } else if (idx == LIBAGX_WRITE_U32S || idx == LIBAGX_WRITE_U32S_ORDERED) {
      memcpy(&address, data, sizeof(address));
      CHECK(address == upload.gpu);
      const struct libagx_imm_write *w = (const void *)upload.data;
      for (unsigned i = 0; i < upload.size / sizeof(*w); ++i) {
         if (watched(w[i].address)) {
            check_store(cs);
            break;
         }
      }
   }
   __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
}

static VkCommandPool pool;
static VkBuffer buffer;
static bool failed;

static VkCommandBuffer
begin(const char *name)
{
   case_name = name;
   stores = unpublished = 0;
   store_cs = NULL;
   memset(store_after, 0, sizeof(store_after));
   VkCommandBuffer cb;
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
   return cb;
}

static void
finish(VkCommandBuffer cb, unsigned expected)
{
   const bool ok = stores == expected && !unpublished;
   printf("%s %-24s %u stores, %u not visible to the host\n",
          ok ? "ok  " : "FAIL", case_name, stores, unpublished);
   failed |= !ok;
   watch_lo = watch_hi = 0;
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

static void
end(VkCommandBuffer cb, unsigned expected)
{
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   finish(cb, expected);
}

static VkQueryPool
query_pool(VkQueryType type, VkQueryPipelineStatisticFlags stats)
{
   const VkQueryPoolCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = type,
      .queryCount = 4,
      .pipelineStatistics = stats,
   };
   VkQueryPool q;
   CHECK(PROC(CreateQueryPool)(device, &info, NULL, &q) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_query_pool, hq, q);
   CHECK(!hq->oq_queries);
   watch_lo = hq->bo->va->addr;
   watch_hi = watch_lo + hq->query_start;
   CHECK(watch_hi > watch_lo);
   return q;
}

static void
work(VkCommandBuffer cb)
{
   PROC(CmdFillBuffer)(cb, buffer, 0, 4096, 1);
}

static void
begin_rendering(VkCommandBuffer cb, uint32_t view_mask)
{
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {64, 64},
      .layerCount = 1,
      .viewMask = view_mask,
   };
   PROC(CmdBeginRendering)(cb, &info);
}

/* Compute invocations: the store is in the same stream as the work. */
static void
check_compute_statistics(void)
{
   VkCommandBuffer cb = begin("compute statistics");
   VkQueryPool q =
      query_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS,
                 VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT);
   PROC(CmdBeginQuery)(cb, q, 0, 0);
   work(cb);
   PROC(CmdEndQuery)(cb, q, 0);
   end(cb, 1);
   PROC(DestroyQueryPool)(device, q, NULL);
}

/* Fragment invocations: the store follows the render in a stream of its own. */
static void
check_graphics_statistics(void)
{
   VkCommandBuffer cb = begin("fragment statistics");
   VkQueryPool q =
      query_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS,
                 VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
   PROC(CmdBeginQuery)(cb, q, 0, 0);
   begin_rendering(cb, 0);
   PROC(CmdEndRendering)(cb);
   PROC(CmdEndQuery)(cb, q, 0);
   end(cb, 1);
   PROC(DestroyQueryPool)(device, q, NULL);
}

/* The queries of the other views are zeroed, then marked available. Only
 * native AGX3 marks them in a store of its own. */
static void
check_multiview_statistics(void)
{
   VkCommandBuffer cb = begin("multiview statistics");
   VkQueryPool q =
      query_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS,
                 VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
   VK_FROM_HANDLE(hk_query_pool, hq, q);
   begin_rendering(cb, 0x3);
   PROC(CmdBeginQuery)(cb, q, 0, 0);
   PROC(CmdEndQuery)(cb, q, 0);
   PROC(CmdEndRendering)(cb);
   end(cb, hk_query_reset_publish_meta_fill(dev->dev.chip, hq->avail_shift) ? 2
                                                                            : 1);
   PROC(DestroyQueryPool)(device, q, NULL);
}

/* Transform feedback outside a render: after the graphics work. */
static void
check_transform_feedback(void)
{
   VkCommandBuffer cb = begin("transform feedback");
   VkQueryPool q = query_pool(VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT, 0);
   PROC(CmdBeginQueryIndexedEXT)(cb, q, 0, 0, 0);
   begin_rendering(cb, 0);
   PROC(CmdEndRendering)(cb);
   work(cb);
   PROC(CmdEndQueryIndexedEXT)(cb, q, 0, 0);
   end(cb, 1);
   PROC(DestroyQueryPool)(device, q, NULL);
}

/* Record a draw with a geometry helper: the helper writes the counters ahead
 * of the render, and the render is not empty. */
static void
draw_with_helper(struct hk_cmd_buffer *cmd)
{
   CHECK(hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.gfx, false));
   libagx_write_u32(cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX, watch_hi, 1);
   cmd->current_cs.gfx->stats.cmds++;
   CHECK(cmd->current_cs.pre_gfx);
}

enum xfb_case {
   /* Compute work recorded before the render leaves its stream open. */
   XFB_COMPUTE_FIRST = 1 << 0,
   /* The render pass is split between two draws of the query. */
   XFB_SPLIT_PASS = 1 << 1,
   /* The query begins and ends outside the render pass. */
   XFB_END_OUTSIDE = 1 << 2,
};

/* A transform feedback query whose counters are written by the geometry
 * helpers of a render. The availability store must follow all of them: the
 * host may read the counters as soon as it sees the store. */
static void
check_transform_feedback_order(const char *name, unsigned flags)
{
   VkCommandBuffer cb = begin(name);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   VkQueryPool q = query_pool(VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT, 0);
   if (flags & XFB_COMPUTE_FIRST) {
      work(cb);
      CHECK(cmd->current_cs.cs);
   }
   const struct hk_cs *compute = cmd->current_cs.cs;

   if (flags & XFB_END_OUTSIDE)
      PROC(CmdBeginQueryIndexedEXT)(cb, q, 0, 0, 0);
   begin_rendering(cb, 0);
   if (!(flags & XFB_END_OUTSIDE))
      PROC(CmdBeginQueryIndexedEXT)(cb, q, 0, 0, 0);

   const unsigned renders = flags & XFB_SPLIT_PASS ? 2 : 1;
   const struct hk_cs *helpers[2];
   uint32_t helpers_seq[2], render_seq[2];
   for (unsigned i = 0; i < renders; ++i) {
      if (i)
         hk_cmd_buffer_end_graphics(cmd);
      CHECK(!cmd->current_cs.pre_gfx);
      draw_with_helper(cmd);
      helpers[i] = cmd->current_cs.pre_gfx;
      helpers_seq[i] = helpers[i]->sync.seq;
      render_seq[i] = cmd->current_cs.gfx->sync.seq;
   }

   if (!(flags & XFB_END_OUTSIDE))
      PROC(CmdEndQueryIndexedEXT)(cb, q, 0, 0);
   PROC(CmdEndRendering)(cb);
   if (flags & XFB_END_OUTSIDE)
      PROC(CmdEndQueryIndexedEXT)(cb, q, 0, 0);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   /* In the stream of the helpers, or in one that waits for it or for its
    * render, which waits for it. */
   for (unsigned i = 0; i < renders; ++i) {
      if (store_cs == helpers[i] ||
          store_after[HK_SYNC_CDM] >= helpers_seq[i] ||
          store_after[HK_SYNC_VDM] >= render_seq[i])
         continue;
      fprintf(stderr, "  %s: available in %s, not ordered after render %u\n",
              name,
              store_cs == compute ? "the compute stream before the render"
              : store_cs == helpers[renders - 1]
                 ? "the stream of the last helpers"
                 : "another stream",
              i);
      failed = true;
   }
   finish(cb, 1);
   PROC(DestroyQueryPool)(device, q, NULL);
}

enum reuse_case {
   /* The first use of the query is around a render, not empty. */
   REUSE_AFTER_RENDER = 1 << 0,
   /* Another query of the pool is reset and used. */
   REUSE_OTHER_QUERY = 1 << 1,
   /* The second use is in a render, not empty. */
   REUSE_IN_RENDER = 1 << 2,
};

/* A query reset and used again in one command buffer. Its second store must
 * follow the reset: erased by it, the query never becomes available, and
 * whoever waits for it hangs. The first store must precede the reset: the
 * query would be available before its second use ends. */
static void
check_reset_reuse(VkQueryType type, unsigned flags)
{
   const bool xfb = type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT;
   char name[64];
   snprintf(name, sizeof(name), "%s%s, reset%s%s", xfb ? "feedback" : "stats",
            flags & REUSE_AFTER_RENDER ? ", render" : "",
            flags & REUSE_OTHER_QUERY ? ", other" : "",
            flags & REUSE_IN_RENDER ? ", render" : "");
   VkCommandBuffer cb = begin(name);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   VkQueryPool q = query_pool(
      type,
      xfb ? 0 : VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
   PROC(CmdResetQueryPool)(cb, q, 0, 4);

   const struct hk_cs *reset = NULL;
   uint32_t reset_seq = 0, reset_after = 0;
   for (unsigned use = 0; use < 2; ++use) {
      const uint32_t query = use && (flags & REUSE_OTHER_QUERY) ? 1 : 0;
      if (use) {
         PROC(CmdResetQueryPool)(cb, q, query, 1);
         reset = cmd->current_cs.cs;
         CHECK(reset);
         const struct hk_cs *cut = reset->sync.dep[HK_SYNC_CDM].cut;
         reset_seq = reset->sync.seq;
         reset_after = cut ? cut->sync.seq : 0;
      }

      if (use && (flags & REUSE_IN_RENDER))
         begin_rendering(cb, 0);
      if (xfb)
         PROC(CmdBeginQueryIndexedEXT)(cb, q, query, 0, 0);
      else
         PROC(CmdBeginQuery)(cb, q, query, 0);

      if (use && (flags & REUSE_IN_RENDER)) {
         draw_with_helper(cmd);
      } else if (!use && (flags & REUSE_AFTER_RENDER)) {
         begin_rendering(cb, 0);
         draw_with_helper(cmd);
         PROC(CmdEndRendering)(cb);
      }

      if (xfb)
         PROC(CmdEndQueryIndexedEXT)(cb, q, query, 0);
      else
         PROC(CmdEndQuery)(cb, q, query);
      if (use && (flags & REUSE_IN_RENDER))
         PROC(CmdEndRendering)(cb);
   }
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   if (store_cs != reset && store_after[HK_SYNC_CDM] < reset_seq) {
      fprintf(stderr, "  %s: the reset may erase the second store\n", name);
      failed = true;
   }
   if (!(flags & REUSE_OTHER_QUERY) && first_store_seq > reset_after) {
      fprintf(stderr, "  %s: the first store may follow the reset\n", name);
      failed = true;
   }
   finish(cb, 2);
   PROC(DestroyQueryPool)(device, q, NULL);
}

/* The size of an acceleration structure. Consecutive queries share a store on
 * native AGX3. */
static void
check_acceleration_structure_size(void)
{
   const VkAccelerationStructureCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = buffer,
      .size = 65536,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
   };
   VkAccelerationStructureKHR as;
   CHECK(PROC(CreateAccelerationStructureKHR)(device, &info, NULL, &as) ==
         VK_SUCCESS);
   VkCommandBuffer cb = begin("structure size");
   VkQueryPool q =
      query_pool(VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, 0);
   PROC(CmdWriteAccelerationStructuresPropertiesKHR)
   (cb, 1, &as, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, q, 0);
   end(cb, 1);
   PROC(DestroyQueryPool)(device, q, NULL);
   PROC(DestroyAccelerationStructureKHR)(device, as, NULL);
}

/* An event set after its data was made available to the host. */
static void
check_event(void)
{
   const VkEventCreateInfo info = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
   VkEvent event;
   CHECK(PROC(CreateEvent)(device, &info, NULL, &event) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_event, ev, event);
   VkCommandBuffer cb = begin("event");
   watch_lo = ev->addr;
   watch_hi = watch_lo + 4;
   work(cb);
   const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
   };
   PROC(CmdSetEvent2)(cb, event, &dep);
   end(cb, 1);
   PROC(DestroyEvent)(device, event, NULL);
}

/* Work the host cannot see the end of keeps the flush it had: resetting
 * queries and copying their results is ordered among GPU work only. */
static void
check_gpu_only(void)
{
   if (!memory_scope_form() || agx_chip_g17_m5(dev->dev.chip) ||
       agx_chip_indirect_geometry_flush(dev->dev.chip))
      return;

   VkCommandBuffer cb = begin("reset and copy");
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   VkQueryPool q =
      query_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS,
                 VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT);
   PROC(CmdResetQueryPool)(cb, q, 0, 4);
   PROC(CmdCopyQueryPoolResults)
   (cb, q, 0, 4, buffer, 0, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   CHECK(cmd->current_cs.cs && !cmd->current_cs.cs->memory_flush_end);
   end(cb, 0);
   PROC(DestroyQueryPool)(device, q, NULL);
}

/* The usage of every vkd3d-proton buffer, which spans its whole allocation and
 * is what ResolveQueryData writes, also on a readback heap. */
#define VKD3D_USAGE                                                            \
   (VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |                                \
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |      \
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |  \
    VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |                                 \
    VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |                                 \
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |     \
    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)

static VkBuffer
create_buffer(VkBufferUsageFlags usage)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536,
      .usage = usage,
   };
   VkBuffer buf;
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buf) == VK_SUCCESS);
   return buf;
}

/* The table of cs if it has exactly one, else NULL. */
static const struct hk_stamp_redirect *
only_table(const struct hk_cs *cs)
{
   return util_dynarray_num_elements(&cs->stamp_redirects,
                                     struct hk_stamp_redirect) == 1
             ? cs->stamp_redirects.data
             : NULL;
}

/* Whether every query of the table's copy can take its value elsewhere. */
static bool
table_usable(const struct hk_cs *cs, const struct hk_stamp_redirect *r)
{
   for (uint32_t i = 0; i < r->count; ++i) {
      if (r->table[i] ||
          hk_cs_query_word_use(cs, r->handle, r->offset_B + i * r->stride_B) !=
             HK_QUERY_WORD_COPIED)
         return false;
   }
   return true;
}

static uint64_t saved_features;
static bool saved_host_qcopy;

/* Record as for a kernel that publishes timestamps on the host. */
static void
begin_host_stamps(void)
{
   saved_features = dev->dev.params.features;
   saved_host_qcopy = dev->host_qcopy_enabled;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   dev->host_qcopy_enabled = true;
}

static void
end_host_stamps(void)
{
   dev->dev.params.features = saved_features;
   dev->host_qcopy_enabled = saved_host_qcopy;
}

/* Copy timestamps to a buffer of the given usage, whose memory another buffer
 * of usage alias also is bound to. Multi-usage host-coherent readback buffers
 * (such as vkd3d-proton heaps) are eligible for the host worker until a
 * disallowed usage or GPU conflict demotes their backing memory. In every case
 * the copy must have a table to take the values of other queries from, up to
 * the largest one. */
static void
check_timestamp_copy(const char *name, VkBufferUsageFlags usage,
                     VkBufferUsageFlags alias, uint32_t count,
                     VkQueryResultFlags flags, bool host, bool table)
{
   begin_host_stamps();
   VkBuffer dst = create_buffer(usage), other = VK_NULL_HANDLE;
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, dst, &req);
   const struct hk_physical_device *pdev = hk_device_physical(dev);
   uint32_t type = 0;
   while (type < pdev->mem_type_count &&
          !((req.memoryTypeBits & BITFIELD_BIT(type)) &&
            (pdev->mem_types[type].propertyFlags &
             VK_MEMORY_PROPERTY_HOST_CACHED_BIT)))
      ++type;
   CHECK(type < pdev->mem_type_count);
   const VkMemoryAllocateFlagsInfo alloc_flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &alloc_flags,
      .allocationSize = req.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &memory) == VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(device, dst, memory, 0) == VK_SUCCESS);
   if (alias) {
      other = create_buffer(alias);
      CHECK(PROC(BindBufferMemory)(device, other, memory, 0) == VK_SUCCESS);
   }

   const VkQueryPoolCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = count + 8,
   };
   VkQueryPool q;
   CHECK(PROC(CreateQueryPool)(device, &info, NULL, &q) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_query_pool, hq, q);
   CHECK(hq->handle);

   VkCommandBuffer cb = begin(name);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   PROC(CmdCopyQueryPoolResults)(cb, q, 8, count, dst, 256, 8, flags);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   unsigned copies = 0, tables = 0, host_copies = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      copies += cs->stats.query_copy_dispatches;
      host_copies += util_dynarray_num_elements(&cs->host_qcopies,
                                                struct hk_host_qcopy_op);
      util_dynarray_foreach(&cs->stamp_redirects, struct hk_stamp_redirect, r) {
         tables++;
         CHECK(r->handle == hq->handle && r->count == count &&
               r->stride_B == hq->query_stride &&
               r->offset_B == hq->query_start + 8 * hq->query_stride &&
               r->wait == !!(flags & VK_QUERY_RESULT_WAIT_BIT));
         CHECK(table_usable(cs, r));
      }
   }
   const bool ok = copies == 1 && tables == table && host_copies == host;
   printf("%s %-24s %u queries, %u tables, %u for the host\n",
          ok ? "ok  " : "FAIL", name, count, tables, host_copies);
   failed |= !ok;

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   PROC(DestroyQueryPool)(device, q, NULL);
   PROC(DestroyBuffer)(device, dst, NULL);
   PROC(DestroyBuffer)(device, other, NULL);
   PROC(FreeMemory)(device, memory, NULL);
   end_host_stamps();
}

/* Occlusion queries and timestamps resolved at the end of a frame. The command
 * buffer joins both copies into one stream, and the timestamps of other
 * commands must still find a table there. */
static void
check_joined_copies(void)
{
   begin_host_stamps();
   VkQueryPool q[2];
   const VkQueryType types[] = {VK_QUERY_TYPE_OCCLUSION,
                                VK_QUERY_TYPE_TIMESTAMP};
   for (unsigned i = 0; i < 2; ++i) {
      const VkQueryPoolCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = types[i],
         .queryCount = 72,
      };
      CHECK(PROC(CreateQueryPool)(device, &info, NULL, &q[i]) == VK_SUCCESS);
   }
   VK_FROM_HANDLE(hk_query_pool, timestamps, q[1]);

   VkCommandBuffer cb = begin("copies in one stream");
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   begin_rendering(cb, 0);
   PROC(CmdBeginQuery)(cb, q[0], 0, 0);
   draw_with_helper(cmd);
   PROC(CmdEndQuery)(cb, q[0], 0);
   PROC(CmdEndRendering)(cb);
   const VkQueryResultFlags wait =
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT;
   PROC(CmdCopyQueryPoolResults)(cb, q[0], 0, 1, buffer, 0, 8, wait);
   PROC(CmdCopyQueryPoolResults)(cb, q[1], 0, 72, buffer, 4096, 8, wait);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   const struct hk_cs *found = NULL;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->stamp_redirects.size) {
         CHECK(!found);
         found = cs;
      }
   }
   CHECK(found);
   const struct hk_stamp_redirect *r = only_table(found);
   const bool isolated_host =
      util_dynarray_num_elements(&found->host_qcopies,
                                 struct hk_host_qcopy_op) == 1;
   const unsigned want_dispatches = isolated_host ? 1 : 2;
   const bool ok = found->stats.query_copy_dispatches == want_dispatches &&
                   r && r->handle == timestamps->handle && r->count == 72 &&
                   table_usable(found, r);
   printf("%s %-24s %u copies%s\n", ok ? "ok  " : "FAIL", case_name,
          (unsigned)found->stats.query_copy_dispatches,
          isolated_host ? " (isolated host_qcopy)" : " joined");
   failed |= !ok;

   watch_lo = watch_hi = 0;
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   for (unsigned i = 0; i < 2; ++i)
      PROC(DestroyQueryPool)(device, q[i], NULL);
   end_host_stamps();
}

static void
check_timestamp_copies(void)
{
   const VkBufferUsageFlags dst = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
   const VkBufferUsageFlags src = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
   const VkQueryResultFlags wait =
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT;

   check_timestamp_copy("copy to private", dst, 0, 72, wait, true, true);
   check_timestamp_copy("copy, no wait", dst, 0, 72, VK_QUERY_RESULT_64_BIT,
                        true, true);
   check_timestamp_copy("copy to source", dst | src, 0, 72, wait, true, true);
   check_timestamp_copy("copy to address",
                        dst | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, 0, 72,
                        wait, true, true);
   check_timestamp_copy("copy to vkd3d", VKD3D_USAGE, 0, 72, wait, true, true);
   check_timestamp_copy(
      "copy to vkd3d dxr",
      VKD3D_USAGE |
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR,
      0, 72, wait, true, true);
   check_timestamp_copy("copy to shared", dst, src, 72, wait, true, true);
   check_timestamp_copy("copy to shared vkd3d", dst, VKD3D_USAGE, 72, wait,
                        true, true);
   check_timestamp_copy("copy of a heap", VKD3D_USAGE, 0,
                        HK_STAMP_REDIRECT_MAX_QUERIES, wait, true, true);
   check_timestamp_copy("copy of too many", VKD3D_USAGE, 0,
                        HK_STAMP_REDIRECT_MAX_QUERIES + 1, wait, true, false);
   check_timestamp_copy(
      "copy to disallowed",
      VKD3D_USAGE | VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT, 0, 72,
      wait, false, true);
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
   bool has_as = false;
   for (uint32_t i = 0; i < ext_count; ++i) {
      has_as |= !strcmp(exts[i].extensionName,
                        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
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
   VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
      .pNext = has_as ? &as_features : NULL,
      .transformFeedback = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &xfb,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &f12,
      .multiview = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .pipelineStatisticsQuery = VK_TRUE,
   };
   const char *extensions[] = {
      VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f11,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = has_as ? 3 : 1,
      .ppEnabledExtensionNames = extensions,
      .pEnabledFeatures = &features,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) == VK_SUCCESS);
   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               (has_as
                   ? VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                   : 0),
   };
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &memory) == VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(device, buffer, memory, 0) == VK_SUCCESS);

   printf("%s, memory scope form: %s\n", agx_chip_name(dev->dev.chip),
          memory_scope_form() ? "yes" : "no");
   check_compute_statistics();
   check_graphics_statistics();
   check_multiview_statistics();
   check_transform_feedback();
   check_transform_feedback_order("feedback", 0);
   check_transform_feedback_order("compute, feedback", XFB_COMPUTE_FIRST);
   check_transform_feedback_order("compute, feedback, end",
                                  XFB_COMPUTE_FIRST | XFB_END_OUTSIDE);
   check_transform_feedback_order("feedback, split pass", XFB_SPLIT_PASS);
   check_transform_feedback_order("compute, split pass",
                                  XFB_COMPUTE_FIRST | XFB_SPLIT_PASS);
   const VkQueryType reused[] = {
      VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT,
      VK_QUERY_TYPE_PIPELINE_STATISTICS,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(reused); ++i) {
      check_reset_reuse(reused[i], 0);
      check_reset_reuse(reused[i], REUSE_OTHER_QUERY);
      check_reset_reuse(reused[i], REUSE_AFTER_RENDER);
      check_reset_reuse(reused[i], REUSE_AFTER_RENDER | REUSE_OTHER_QUERY);
      check_reset_reuse(reused[i], REUSE_AFTER_RENDER | REUSE_IN_RENDER);
   }
   if (has_as)
      check_acceleration_structure_size();
   check_event();
   check_gpu_only();
   check_timestamp_copies();
   check_joined_copies();

   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
