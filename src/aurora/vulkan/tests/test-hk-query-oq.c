/* SPDX-License-Identifier: MIT
 * Calls the real deferred occlusion-availability resolver (hk_query_oq.c) and
 * hk_sync on mock control streams; no GPU or DRM calls.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util/ralloc.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_event.h"
#include "hk_query_oq.h"
#include "hk_queue.h"
#include "aurora/libagx/query.h"
#include "vk_common_entrypoints.h"

/* Keep this test's assert()s in NDEBUG builds. */
#undef NDEBUG
#include <assert.h>

static unsigned tests, failures;
static void *test_context;

#define T(name, cond)                                                          \
   do {                                                                        \
      tests++;                                                                 \
      if (!(cond)) {                                                           \
         failures++;                                                           \
         printf("FAIL %s line%d\n", name, __LINE__);                           \
      } else                                                                   \
         printf("PASS %s\n", name);                                            \
   } while (0)

/* hk_dispatch_imm_writes() emits the queued stores of a kept stream. The mock
 * records which stream it was called for and how many stores it carried. */
#define MAX_DISPATCH 8
static struct {
   struct hk_cs *cs;
   unsigned writes;
} dispatched[MAX_DISPATCH];
static unsigned ndispatched;
static unsigned memory_flushes;
static unsigned cs_allocs;
static bool rotate_on_fill;
static unsigned rotate_on_queue_write_call;
static unsigned seal_on_queue_write_call;
static bool seal_on_count;
static bool seal_on_dispatch_imm;

static struct hk_cs *add(struct hk_cmd_buffer *c, bool compute);

void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   if (ndispatched == MAX_DISPATCH)
      abort();
   dispatched[ndispatched].cs = cs;
   dispatched[ndispatched].writes =
      util_dynarray_num_elements(&cs->imm_writes, struct libagx_imm_write);
   ndispatched++;
   if (seal_on_dispatch_imm) {
      seal_on_dispatch_imm = false;
      util_dynarray_clear(&cs->imm_writes);
      cs->stats.cmds++;
      cs->g18_dispatch_sealed = true;
   }
}

/* No buffer copies are queued here. */
void
hk_copy_pending_flush(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

VkResult
__vk_errorf(const void *obj, VkResult error, const char *file, int line,
            const char *format, ...)
{
   (void)obj;
   (void)file;
   (void)line;
   (void)format;
   return error;
}

void
hk_cmd_note_alias_fd_dep(struct hk_cmd_buffer *cmd, const VkDependencyInfo *dep)
{
   (void)cmd;
   (void)dep;
}

/* No shader stores here. */
void
hk_render_stores_barrier(struct hk_cmd_buffer *cmd,
                         const VkDependencyInfo *info)
{
   (void)cmd;
   (void)info;
}

/* No buffer markers are pending here. */
void
hk_marker_pending_drain_slow(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

/* No tiled uploads are queued here. */
void
hk_tiled_upload_pending_flush(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

/* No AGX3C AS builds are queued here. */
void
hk_m5_as_build_pending_flush(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

/* No tessellation batches are queued here. */
void
hk_tess_batch_flush(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
}

bool
hk_optimize_empty_vdm(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   return false;
}

void *
hk_cmd_buffer_emit_vdm_terminate(struct hk_cmd_buffer *cmd, void *current)
{
   (void)cmd;
   return current;
}

void
hk_g17p_storage_mark_render_dirty(struct hk_cmd_buffer *cmd,
                                  const struct hk_rendering_state *render,
                                  bool mid_pass_split)
{
   (void)cmd;
   (void)render;
   (void)mid_pass_split;
}

uint64_t
hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data, uint32_t size,
               uint32_t alignment)
{
   (void)cmd;
   (void)data;
   (void)size;
   (void)alignment;
   return 0x1000;
}

uint64_t
hk_pool_usc_upload(struct hk_cmd_buffer *cmd, const void *data, uint32_t size,
                   uint32_t alignment)
{
   (void)cmd;
   (void)data;
   (void)size;
   (void)alignment;
   return 0x2000;
}

/* Mirror src/vulkan/runtime/vk_synchronization.c:vk_common_CmdWaitEvents()
 * so legacy hk_CmdWaitEvents() can be unit-tested without linking
 * libvulkan_runtime: lower each event wait with src->src stages, then record
 * the follow-up src->dst stage barrier as hk_CmdPipelineBarrier2() does: in a
 * render pass it covers only the work of the pass. */
VKAPI_ATTR void VKAPI_CALL
vk_common_CmdWaitEvents(VkCommandBuffer commandBuffer, uint32_t eventCount,
                        const VkEvent *pEvents,
                        VkPipelineStageFlags srcStageMask,
                        VkPipelineStageFlags dstStageMask,
                        uint32_t memoryBarrierCount,
                        const VkMemoryBarrier *pMemoryBarriers,
                        uint32_t bufferMemoryBarrierCount,
                        const VkBufferMemoryBarrier *pBufferMemoryBarriers,
                        uint32_t imageMemoryBarrierCount,
                        const VkImageMemoryBarrier *pImageMemoryBarriers)
{
   (void)memoryBarrierCount;
   (void)pMemoryBarriers;
   (void)bufferMemoryBarrierCount;
   (void)pBufferMemoryBarriers;
   (void)imageMemoryBarrierCount;
   (void)pImageMemoryBarriers;

   if (eventCount == 0)
      return;

   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VkMemoryBarrier2 stage_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = srcStageMask,
      .dstStageMask = srcStageMask,
   };
   VkDependencyInfo *deps = calloc(eventCount, sizeof(*deps));
   if (!deps)
      abort();
   for (uint32_t i = 0; i < eventCount; ++i) {
      deps[i] = (VkDependencyInfo){
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &stage_barrier,
      };
   }
   hk_CmdWaitEvents2(commandBuffer, eventCount, pEvents, deps);
   free(deps);

   const VkMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = srcStageMask,
      .dstStageMask = dstStageMask,
   };
   const VkDependencyInfo bar_info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &bar,
   };
   if (cmd->sync.in_pass)
      hk_sync_pass_pipeline_barrier(cmd, &bar_info, hk_sync_image_class(cmd));
   else
      hk_sync_pipeline_barrier_info(cmd, &bar_info, hk_sync_image_class(cmd));
}

void
hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

/* The depth value tracking counts here; nothing reads the counters. */
uint32_t hk_zclear_stats[HK_ZCLEAR_STAT_COUNT];
bool hk_zclear_stats_enabled;

/* No robust-index repairs are queued here. */
void
hk_flush_robust_index_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_g17p_mesh_skip_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_dgc_patch_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_vdm_truncate_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_pending_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

bool
hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* Timestamp copies, as hk_record_stamp_copies() received them. Only the
 * event fixtures allow copies; elsewhere emitting one is a bug. A copy from
 * address zero is what faults the GPU. */
static bool allow_copies;
static unsigned recorded_copies, null_copies;

void
hk_record_stamp_copies(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       const struct hk_stamp_copy *copies, unsigned count)
{
   (void)cmd;
   (void)cs;
   if (!allow_copies)
      abort();
   for (unsigned i = 0; i < count; ++i) {
      recorded_copies++;
      if (!copies[i].src.addr || copies[i].src.event)
         null_copies++;
   }
}

/* These devices never map memory at a second address, so the real
 * function adds no flush either.
 */
void
hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

/* hk_sync.c references these for recording paths these fixtures never take. */
void
hk_flush_query_resets(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                       uint64_t address, uint64_t size, uint32_t value)
{
   (void)address; (void)size; (void)value;
   if (!target || !*target)
      abort();
   if (rotate_on_fill) {
      rotate_on_fill = false;
      *target = add(cmd, true);
   }
   (*target)->stats.cmds++;
}

struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd, struct hk_uploader *uploader,
                         uint32_t size, uint32_t alignment,
                         enum hk_cmd_bo_type type)
{
   (void)cmd; (void)uploader; (void)type;
   /* A standalone G17P timestamp's scratch store (stamp_carrier_launch()). */
   return (struct agx_ptr){
      .cpu = rzalloc_size(test_context, size),
      .gpu = (uint64_t)++cs_allocs * alignment,
   };
}

struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   (void)cmd;
   return (struct agx_ptr){
      .cpu = rzalloc_size(test_context, size),
      .gpu = (uint64_t)++cs_allocs * alignment,
   };
}

void
hk_drm_attachment_set_init(struct hk_drm_attachment_set *set)
{
   (void)set;
}

void
hk_m5_materialize_deferred_colors(struct hk_cmd_buffer *cmd,
                                  struct hk_robust_index_batch *batch)
{
   (void)batch;
   if (cmd->used_gfx)
      cmd->state.gfx.render.deferred_color_mask = 0;
}

void
hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why)
{
   (void)why;
   if (cmd->state.deferred_clear_count)
      abort();
}

/* Event stream commands are represented by their dispatch count. */
void
hk_queue_write(struct hk_cmd_buffer *cmd, uint64_t address, uint32_t value,
               bool after_gfx)
{
   (void)address;
   (void)value;
   if (after_gfx || !cmd->current_cs.cs)
      abort();
   if (rotate_on_queue_write_call && --rotate_on_queue_write_call == 0)
      cmd->current_cs.cs = add(cmd, true);
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.cs, true);
   cs->stats.cmds++;
   if (seal_on_queue_write_call && --seal_on_queue_write_call == 0)
      cs->g18_dispatch_sealed = true;
}

void
hk_g17p_storage_cmd_note_barrier(struct hk_cmd_buffer *cmd,
                                 const VkDependencyInfo *info)
{
   (void)cmd;
   (void)info;
}

void
hk_g17p_storage_cmd_note_initial_transition(struct hk_cmd_buffer *cmd,
                                            struct hk_image *image,
                                            uint32_t base_mip,
                                            uint32_t base_layer,
                                            uint32_t layer_count,
                                            VkImageLayout new_layout)
{
   (void)cmd;
   (void)image;
   (void)base_mip;
   (void)base_layer;
   (void)layer_count;
   (void)new_layout;
}

bool
brl_discard_init_prepare(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info,
                         uint16_t ax03_src, uint16_t *dst_kinds)
{
   (void)cmd;
   (void)ax03_src;
   (void)dst_kinds;
   if (info->imageMemoryBarrierCount)
      abort();
   return false;
}

void
brl_discard_init_record(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info,
                        uint16_t dst_kinds)
{
   (void)cmd;
   (void)info;
   (void)dst_kinds;
   abort();
}

void
hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs, size_t space)
{
   (void)cmd;
   (void)cs;
   /* Only for the flush of an event write. */
   if (space != AGX3_CDM_BARRIER_SIZE)
      abort();
}

bool
hk_cmd_alias_scope(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   return false;
}

/* No memory aliases here, so no barrier needs a patch site. */
void
hk_cdm_note_alias_site(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

void
hk_cdm_note_alias_site_flags(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             uint32_t flags)
{
   (void)cmd;
   (void)cs;
   (void)flags;
}

/* Nothing here defers an attachment dependency. */
void
hk_cdm_flush_deferred_att(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   assert(!cs || !cs->pending_att_flush);
}

/* Nothing here defers a compute-to-graphics visibility flush. */
void
hk_cdm_flush_deferred_gfx_vis(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   assert(!cs || (!cs->pending_gfx_visibility_flush &&
                  !cs->pending_image_write_flush));
}

bool
hk_cdm_visibility_flush_needed(const struct hk_device *dev,
                               const struct hk_cs *cs, bool memory)
{
   (void)dev;
   (void)cs;
   (void)memory;
   return false;
}

void
hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs)
{
   (void)dev;
   (void)cs;
}

static const struct hk_cs *flushed;

/* Only an event write flushes here, with memory scope: the host polls it. */
void
hk_cdm_visibility_flush(struct hk_device *dev, struct hk_cs *cs, bool memory)
{
   (void)dev;
   flushed = cs;
   if (!memory)
      abort();
   memory_flushes++;
}

/* The only dispatch here is the one that counts the reset of an event, behind
 * what clears its status: where, and after how many commands of the stream. */
static uint64_t counted_at;
static unsigned cmds_ahead_of_count, flushes_ahead_of_count;

void
hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                     enum agx_barrier barrier, enum libagx_program idx,
                     void *data, size_t data_size)
{
   (void)grid;
   if (idx != LIBAGX_COUNT_EVENT_RESET || barrier != AGX_BARRIER_ALL ||
       data_size != sizeof(counted_at) || !cmd->current_cs.cs)
      abort();
   memcpy(&counted_at, data, sizeof(counted_at));
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.cs, true);
   cmds_ahead_of_count = cs->stats.cmds++;
   flushes_ahead_of_count = memory_flushes;
   if (seal_on_count) {
      seal_on_count = false;
      cs->g18_dispatch_sealed = true;
   }
}

static enum agx_chip test_chip = AGX_CHIP_G17P;

static struct hk_cmd_buffer *
new_cmd(void)
{
   struct hk_cmd_buffer *c = rzalloc_size(test_context, sizeof(*c));
   struct hk_device *dev = rzalloc_size(test_context, sizeof(*dev));
   if (!c || !dev)
      abort();
   dev->dev.chip = test_chip;
   c->vk.base.device = &dev->vk;
   c->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&c->control_streams);
   util_dynarray_init(&c->sync_pass_records, NULL);
   ndispatched = 0;
   memory_flushes = 0;
   cs_allocs = 0;
   rotate_on_fill = false;
   rotate_on_queue_write_call = 0;
   seal_on_queue_write_call = 0;
   seal_on_count = false;
   seal_on_dispatch_imm = false;
   return c;
}

/* Streams are heap-allocated like the driver's: a dropped stream is freed by
 * hk_cs_destroy(). */
static struct hk_cs *
add(struct hk_cmd_buffer *c, bool compute)
{
   struct hk_cs *s = calloc(1, sizeof(*s));
   if (!s)
      abort();
   s->type = compute ? HK_CS_CDM : HK_CS_VDM;
   list_addtail(&s->node, &c->control_streams);
   hk_sync_stream_created(c, s, &s, compute);
   return s;
}

static unsigned
nstreams(struct hk_cmd_buffer *c)
{
   return list_length(&c->control_streams);
}

static bool
listed(struct hk_cmd_buffer *c, const struct hk_cs *cs)
{
   list_for_each_entry(struct hk_cs, it, &c->control_streams, node) {
      if (it == cs)
         return true;
   }
   return false;
}

/* A post-graphics stream holding `count` availability stores for queries
 * ended by `render`, deferred as hk_cmd_buffer_end_compute_internal() would. */
static struct hk_cs *
add_post(struct hk_cmd_buffer *c, struct hk_cs *render, unsigned count,
         uint32_t first_handle)
{
   struct hk_cs *post = add(c, true);
   post->sync.dep[HK_SYNC_VDM].cut = render;
   post->imm_writes = UTIL_DYNARRAY_INIT;
   post->oq_stamps = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < count; ++i) {
      const struct libagx_imm_write write = {0};
      const struct hk_oq_stamp stamp = {
         .handle = first_handle + i,
         .offset_B = 8 * (first_handle + i),
         .render_seq = render->sync.seq,
      };
      util_dynarray_append(&post->imm_writes, write);
      util_dynarray_append(&post->oq_stamps, stamp);
   }
   return post;
}

static bool
deferred(struct hk_cmd_buffer *c, struct hk_cs *post)
{
   return hk_defer_oq_available(c, post) && post->oq_avail_deferred;
}

static bool
slot_is(const struct hk_cs *render, unsigned slot, uint32_t handle)
{
   return render->oq_stamp[slot].handle == handle &&
          render->oq_stamp[slot].offset_B == 8 * handle;
}

/* A finalized render with queries still staged inline, as after
 * vkCmdEndRendering with no post-graphics stream. */
static struct hk_cs *
add_inline_render(struct hk_cmd_buffer *cmd, unsigned count)
{
   struct hk_cs *render = add(cmd, false);
   for (unsigned i = 0; i < count; ++i) {
      const uint32_t offset = 8 * (i + 1);
      render->oq_pending[i] = (struct hk_oq_pending){
         .avail_addr = 0x10000 + offset,
         .handle = i + 1,
         .offset_B = offset,
         .avail_size = 8,
      };
   }
   render->oq_pending_count = count;
   cmd->state.oq_pending_render = render;
   return render;
}

static struct hk_cs *
last_cs(struct hk_cmd_buffer *cmd)
{
   return list_last_entry(&cmd->control_streams, struct hk_cs, node);
}

static void
test_inline_stamps(void)
{
   const unsigned order[] = {1, 2, 0};
   for (unsigned count = 1; count <= ARRAY_SIZE(order); ++count) {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *render = add_inline_render(cmd, count);
      hk_resolve_pending_oq_available(cmd);

      for (unsigned i = 0; i < count; ++i)
         T("inline query uses the next free stamp", slot_is(render, order[i], i + 1));
      T("inline stamping allocates no post-graphics stream",
        cs_allocs == 0 && nstreams(cmd) == 1 && ndispatched == 0 &&
           !cmd->current_cs.post_gfx);
      T("inline staging is cleared", !cmd->state.oq_pending_render &&
                                        render->oq_pending_count == 0);
   }
}

static void
test_inline_fallback(bool start_timestamp)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   const unsigned count = start_timestamp ? 3 : 1;
   struct hk_cs *render = add_inline_render(cmd, count);
   if (start_timestamp)
      render->timestamp.start.handle = 9;
   else
      cmd->sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_VDM].cut = render;

   hk_resolve_pending_oq_available(cmd);
   struct hk_cs *post = last_cs(cmd);
   T("blocked inline stamping stages a post-graphics stream",
     cs_allocs == 1 && post != render && post->oq_avail_deferred &&
        post->sync.dep[HK_SYNC_VDM].cut == render &&
        !cmd->state.oq_pending_render && render->oq_pending_count == 0);

   hk_resolve_deferred_oq_available(cmd);
   T("blocked inline stamping dispatches all stores after the render",
     ndispatched == 1 && dispatched[0].cs == post &&
        dispatched[0].writes == count && nstreams(cmd) == 2);
}

static void
test_inline_copy(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *render1 = add_inline_render(cmd, 1);
   cmd->sync.kind_override = HK_SYNC_ALL;
   struct hk_cs *copy = hk_query_command_cs(cmd);
   if (!copy)
      abort();
   copy->stats.cmds++;
   cmd->sync.kind_override = 0;
   hk_cmd_buffer_end_compute(cmd);

   struct hk_cs *post1 = list_first_entry(&render1->node, struct hk_cs, node);
   T("query copy waits for post1", post1 != copy && post1->oq_avail_deferred &&
                                     copy->sync.dep[HK_SYNC_CDM].cut == post1);

   struct hk_cs *render2 = add(cmd, false);
   struct hk_cs *post2 = add_post(cmd, render2, 4, 2);
   T("second render's four queries are deferred", deferred(cmd, post2));
   hk_resolve_deferred_oq_available(cmd);

   T("reverse resolution preserves post1 before the copy",
     listed(cmd, post1) && post1->node.next == &copy->node &&
        copy->sync.dep[HK_SYNC_CDM].cut == post1);
   T("reverse resolution keeps the stores of each render in its own dispatch",
     ndispatched == 2 && dispatched[0].cs == post1 && dispatched[0].writes == 1 &&
        dispatched[1].cs == post2 && dispatched[1].writes == 4);
}

static void
test_inline_transition(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *render = add_inline_render(cmd, 1);
   brl_sync_transition_prepare(cmd, HK_SYNC_GFX);
   T("layout transition waits for the render, not query availability",
     cmd->sync.brl_transition_dep[HK_SYNC_VDM].cut == render &&
        cmd->sync.brl_transition_dep[HK_SYNC_CDM].cut == NULL);

   /* Beginning a transition flushes inline availability before setting
    * brl_transition_active, so the availability stream is never tagged as a
    * transition stream and brl_sync_transition_end() does not order later
    * graphics work behind it. */
   brl_sync_transition_begin(cmd);
   struct hk_cs *post = last_cs(cmd);
   brl_sync_transition_end(cmd, HK_SYNC_GFX);
   T("transition begin flushes inline availability outside the transition",
     post != render && post->oq_avail_deferred && !post->sync.brl_transition &&
        (post->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
        cmd->sync.req[util_logbase2(HK_SYNC_GFX)][HK_SYNC_CDM].cut == NULL);
}

static void
test_inline_event(bool wait)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *render = add_inline_render(cmd, 1);
   struct agx_va va = {.addr = 0x20000};
   struct agx_bo bo = {.va = &va};
   struct hk_event event = {
      .base.type = VK_OBJECT_TYPE_EVENT,
      .bo = &bo,
      .addr = va.addr,
   };
   const VkEvent handle = hk_event_to_handle(&event);
   const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
   };
   if (wait)
      hk_CmdWaitEvents2(hk_cmd_buffer_to_handle(cmd), 1, &handle, &info);
   else
      hk_CmdResetEvent2(hk_cmd_buffer_to_handle(cmd), handle, barrier.srcStageMask);

   struct hk_cs *post = list_first_entry(&render->node, struct hk_cs, node);
   struct hk_cs *event_cs = wait ? add(cmd, true) : last_cs(cmd);
   if (wait) {
      T("work after an event wait waits for the render, not post-graphics availability",
        post != render && post != event_cs && post->oq_avail_deferred &&
           event_cs->sync.dep[HK_SYNC_VDM].cut == render &&
           event_cs->sync.dep[HK_SYNC_CDM].cut == NULL);
   } else {
      T("event write waits for post-graphics availability",
        post != render && post != event_cs && post->oq_avail_deferred &&
           event_cs->sync.dep[HK_SYNC_CDM].cut == post);
   }
}

static void
test_inline_pending_timestamp(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *render = add_inline_render(cmd, 1);
   cmd->sync.pending_start_ts = (struct agx_timestamp_req){.handle = 9, .offset_B = 16};
   cmd->sync.pending_start_ts_unordered = true;
   hk_sync_flush_pending_timestamp(cmd);

   struct hk_cs *post = last_cs(cmd);
   T("flushed timestamp reaches the end of the post-graphics stream",
     post != render && !post->timestamp.start.handle &&
        post->timestamp.end.handle == 9 && post->timestamp.end.offset_B == 16);
   T("flushing clears the pending timestamp and its unordered flag",
     !cmd->sync.pending_start_ts.handle && !cmd->sync.pending_start_ts_unordered &&
        !cmd->sync.has_unordered_start_ts);
}

static void
test_defer(void)
{
   struct hk_cmd_buffer *c = new_cmd();
   struct hk_cs *render = add(c, false);

   struct hk_cs *post = add_post(c, render, 2, 1);
   T("defer accepts stores that all ride on one render", deferred(c, post));

   post = add_post(c, render, 0, 1);
   T("defer refuses a stream without availability stores",
     !hk_defer_oq_available(c, post));

   post = add_post(c, render, 1, 1);
   const struct libagx_imm_write extra = {0};
   util_dynarray_append(&post->imm_writes, extra);
   T("defer refuses other immediate writes", !hk_defer_oq_available(c, post));

   post = add_post(c, render, 1, 1);
   post->stats.cmds = 1;
   T("defer refuses a stream with commands", !hk_defer_oq_available(c, post));

   post = add_post(c, render, 1, 1);
   post->timestamp.end.handle = 9;
   T("defer refuses a stream an API timestamp rides on",
     !hk_defer_oq_available(c, post));

   post = add_post(c, render, 1, 1);
   post->query_reset_pending = true;
   T("defer refuses a stream with a pending query reset",
     !hk_defer_oq_available(c, post));

   struct hk_cs *other = add(c, false);
   post = add_post(c, render, 2, 1);
   ((struct hk_oq_stamp *)post->oq_stamps.data)[1].render_seq = other->sync.seq;
   T("defer refuses stores ended by different renders",
     !hk_defer_oq_available(c, post));
}

static void
test_stamped(void)
{
   struct hk_cmd_buffer *c = new_cmd();
   struct hk_cs *render = add(c, false);
   struct hk_cs *post = add_post(c, render, 1, 5);
   T("stamped fixture defers", deferred(c, post));
   const unsigned before = nstreams(c);
   hk_resolve_deferred_oq_available(c);
   T("stamped: the render carries the store in the vertex-end slot",
     slot_is(render, 1, 5));
   T("stamped: the firmware-written fragment-end slot stays free",
     render->oq_stamp[3].handle == 0);
   T("stamped: the stream is dropped", nstreams(c) == before - 1);
   T("stamped: nothing is dispatched", ndispatched == 0);

   /* API timestamps ride on vertex start (0) and fragment end (3): the stores
    * take the free slots in order 1, 2. */
   c = new_cmd();
   render = add(c, false);
   render->timestamp.start.handle = 40;
   render->timestamp.end.handle = 41;
   post = add_post(c, render, 2, 7);
   T("stamped with API timestamps fixture defers", deferred(c, post));
   hk_resolve_deferred_oq_available(c);
   T("stamped: API timestamp slots are left alone",
     render->oq_stamp[0].handle == 0 && render->oq_stamp[3].handle == 0);
   T("stamped: stores take slots 1 then 2",
     slot_is(render, 1, 7) && slot_is(render, 2, 8));
   T("stamped: no dispatch with API timestamps", ndispatched == 0);

   /* Another occlusion store already rides on the vertex-end slot. */
   c = new_cmd();
   render = add(c, false);
   render->oq_stamp[1] = (struct agx_timestamp_req){.handle = 11, .offset_B = 88};
   post = add_post(c, render, 1, 12);
   T("stamped with an occupied slot fixture defers", deferred(c, post));
   hk_resolve_deferred_oq_available(c);
   T("stamped: the store skips the occupied slot",
     render->oq_stamp[1].handle == 11 && slot_is(render, 2, 12));
   T("stamped: dropped with an occupied slot", !listed(c, post) && ndispatched == 0);

   /* Three host-written slots carry three stores, vertex start last. */
   c = new_cmd();
   render = add(c, false);
   post = add_post(c, render, 3, 20);
   T("stamped three fixture defers", deferred(c, post));
   hk_resolve_deferred_oq_available(c);
   T("stamped: three stores take slots 1, 2 then 0",
     slot_is(render, 1, 20) && slot_is(render, 2, 21) &&
        slot_is(render, 0, 22) && render->oq_stamp[3].handle == 0 &&
        !listed(c, post) && ndispatched == 0);

   /* A fourth store does not fit: the fragment end is not a candidate even
    * when free, so the stream keeps its compute store. */
   c = new_cmd();
   render = add(c, false);
   post = add_post(c, render, 4, 30);
   T("stamped four fixture defers", deferred(c, post));
   hk_resolve_deferred_oq_available(c);
   T("stamped: four stores never use the fragment-end slot",
     render->oq_stamp[3].handle == 0 && render->oq_stamp[1].handle == 0 &&
        ndispatched == 1 && dispatched[0].cs == post &&
        dispatched[0].writes == 4);
}

static void
test_keep(void)
{
   /* The stream became the tail an API timestamp rides on while deferred. */
   struct hk_cmd_buffer *c = new_cmd();
   struct hk_cs *render = add(c, false);
   struct hk_cs *post = add_post(c, render, 1, 1);
   T("keep (timestamp) fixture defers", deferred(c, post));
   post->timestamp.end.handle = 9;
   hk_resolve_deferred_oq_available(c);
   T("keep: a later API timestamp keeps the store",
     ndispatched == 1 && dispatched[0].cs == post && listed(c, post) &&
        render->oq_stamp[3].handle == 0);

   /* A later query reset (or any compute) waits on the deferred stream. */
   c = new_cmd();
   render = add(c, false);
   post = add_post(c, render, 1, 1);
   T("keep (reset) fixture defers", deferred(c, post));
   struct hk_cs *reset = add(c, true);
   reset->sync.dep[HK_SYNC_CDM].cut = post;
   hk_resolve_deferred_oq_available(c);
   T("keep: a later query reset waiting on the stream keeps the store",
     ndispatched == 1 && dispatched[0].cs == post && render->oq_stamp[3].handle == 0);

   /* Later compute waits on the render. */
   c = new_cmd();
   render = add(c, false);
   post = add_post(c, render, 1, 1);
   T("keep (render wait) fixture defers", deferred(c, post));
   struct hk_cs *later = add(c, true);
   later->sync.dep[HK_SYNC_VDM].cut = render;
   hk_resolve_deferred_oq_available(c);
   T("keep: compute waiting on the render keeps the store",
     ndispatched == 1 && dispatched[0].cs == post);

   /* The command buffer's tail requirement names the render. */
   c = new_cmd();
   render = add(c, false);
   post = add_post(c, render, 1, 1);
   T("keep (tail) fixture defers", deferred(c, post));
   c->sync.req[0][HK_SYNC_VDM].cut = render;
   hk_resolve_deferred_oq_available(c);
   T("keep: a tail requirement on the render keeps the store",
     ndispatched == 1 && dispatched[0].cs == post);

   /* The stream does not wait on the render that ended the queries. */
   c = new_cmd();
   render = add(c, false);
   struct hk_cs *next = add(c, false);
   post = add_post(c, render, 1, 1);
   post->sync.dep[HK_SYNC_VDM].cut = next;
   T("keep (wrong render) fixture defers", deferred(c, post));
   hk_resolve_deferred_oq_available(c);
   T("keep: a stream not waiting on its render keeps the store",
     ndispatched == 1 && dispatched[0].cs == post && render->oq_stamp[3].handle == 0);
}

/* Fill every slot of a render: API timestamps on 0 and 3, other stores on 1/2. */
static void
fill_slots(struct hk_cs *render, uint32_t base)
{
   render->timestamp.start.handle = base;
   render->timestamp.end.handle = base + 1;
   render->oq_stamp[1] = (struct agx_timestamp_req){.handle = base + 2};
   render->oq_stamp[2] = (struct agx_timestamp_req){.handle = base + 3};
}

static void
test_movable(void)
{
   /* More stores than free slots on the render, and nothing later: the stream
    * is MOVABLE and, with no later movable stream, dispatched at the end. */
   struct hk_cmd_buffer *c = new_cmd();
   struct hk_cs *r1 = add(c, false);
   r1->timestamp.end.handle = 300;
   r1->oq_stamp[1] = (struct agx_timestamp_req){.handle = 301};
   struct hk_cs *p1 = add_post(c, r1, 3, 1);
   T("short-of-slots fixture defers", deferred(c, p1));
   hk_resolve_deferred_oq_available(c);
   T("movable: too few free slots dispatches the stores, slots unchanged",
     ndispatched == 1 && dispatched[0].cs == p1 && dispatched[0].writes == 3 &&
        r1->oq_stamp[2].handle == 0 && r1->oq_stamp[0].handle == 0);

   /* Two full renders in order. The later stream is MOVABLE and stays, a
    * compute stream waiting on the later render; the earlier stream joins it,
    * so one dispatch carries both stores. */
   c = new_cmd();
   r1 = add(c, false);
   fill_slots(r1, 100);
   p1 = add_post(c, r1, 1, 1);
   struct hk_cs *r2 = add(c, false);
   fill_slots(r2, 200);
   struct hk_cs *p2 = add_post(c, r2, 1, 2);
   T("in-order movable fixtures defer", deferred(c, p1) && deferred(c, p2));
   hk_resolve_deferred_oq_available(c);
   T("movable in order: the earlier stream joins the movable one",
     ndispatched == 1 && dispatched[0].cs == p2 && dispatched[0].writes == 2 &&
        !listed(c, p1) && listed(c, p2));

   /* The earlier stream waits on the later render: nothing after it waits on
    * that render, so it is MOVABLE; the later stream (waiting on the earlier
    * render) is then kept because the movable one still waits past it. */
   c = new_cmd();
   r1 = add(c, false);
   fill_slots(r1, 100);
   r2 = add(c, false);
   fill_slots(r2, 200);
   p1 = add_post(c, r2, 1, 1);
   p2 = add_post(c, r1, 1, 2);
   T("out-of-order movable fixtures defer", deferred(c, p1) && deferred(c, p2));
   hk_resolve_deferred_oq_available(c);
   T("movable out of order: the kept stream goes first, the movable one last",
     ndispatched == 2 && dispatched[0].cs == p2 && dispatched[1].cs == p1 &&
        dispatched[0].writes == 1 && dispatched[1].writes == 1);

   /* A free render whose store was deferred after a movable stream that waits
    * on a later render: the movable stream counts as compute waiting past the
    * free render, so its store is kept too (in place), the movable one last. */
   c = new_cmd();
   r1 = add(c, false);
   r2 = add(c, false);
   fill_slots(r2, 200);
   p2 = add_post(c, r2, 1, 2);
   p1 = add_post(c, r1, 1, 1);
   T("movable-then-free fixtures defer", deferred(c, p2) && deferred(c, p1));
   hk_resolve_deferred_oq_available(c);
   T("a free render's store is kept behind a movable stream's later wait",
     r1->oq_stamp[3].handle == 0 && ndispatched == 2 && dispatched[0].cs == p1 &&
        dispatched[1].cs == p2);
}

/* Resolution runs from the end of the command buffer: a later stream whose
 * render carries its stores is gone before earlier streams are judged. */
static void
test_order(void)
{
   struct hk_cmd_buffer *c = new_cmd();
   struct hk_cs *r[3], *p[3];
   for (unsigned i = 0; i < 3; ++i) {
      r[i] = add(c, false);
      p[i] = add_post(c, r[i], 1, 1 + i);
   }
   T("three passes defer", deferred(c, p[0]) && deferred(c, p[1]) && deferred(c, p[2]));
   const unsigned before = nstreams(c);
   hk_resolve_deferred_oq_available(c);
   T("order: every render carries its own store",
     slot_is(r[0], 1, 1) && slot_is(r[1], 1, 2) && slot_is(r[2], 1, 3));
   T("order: all three streams dropped, nothing dispatched",
     nstreams(c) == before - 3 && ndispatched == 0);

   /* The last render is full: its stream stays as compute waiting on that
    * render, so the earlier render may not carry its store; the earlier
    * store joins the remaining stream instead of a compute command of its
    * own. */
   c = new_cmd();
   r[0] = add(c, false);
   p[0] = add_post(c, r[0], 1, 1);
   r[1] = add(c, false);
   fill_slots(r[1], 200);
   p[1] = add_post(c, r[1], 1, 2);
   T("free-then-full fixtures defer", deferred(c, p[0]) && deferred(c, p[1]));
   hk_resolve_deferred_oq_available(c);
   T("order: the earlier store joins the remaining later stream",
     r[0]->oq_stamp[3].handle == 0 && ndispatched == 1 &&
        dispatched[0].cs == p[1] && dispatched[0].writes == 2 &&
        !listed(c, p[0]));

   /* As above, but a later reset of the first query waits on its stream: the
    * store may not move past that reset, so it stays in place. */
   c = new_cmd();
   r[0] = add(c, false);
   p[0] = add_post(c, r[0], 1, 1);
   r[1] = add(c, false);
   fill_slots(r[1], 200);
   p[1] = add_post(c, r[1], 1, 2);
   T("free-then-full-reset fixtures defer", deferred(c, p[0]) && deferred(c, p[1]));
   struct hk_cs *waiter = add(c, true);
   waiter->sync.dep[HK_SYNC_CDM].cut = p[0];
   hk_resolve_deferred_oq_available(c);
   T("order: a store something waits on does not join a later stream",
     r[0]->oq_stamp[3].handle == 0 && ndispatched == 2 &&
        dispatched[0].cs == p[0] && dispatched[1].cs == p[1] &&
        listed(c, p[0]));

   /* Many queries in each of three passes, more than any render has slots
    * for: one compute command carries every store. */
   c = new_cmd();
   for (unsigned i = 0; i < 3; ++i) {
      r[i] = add(c, false);
      p[i] = add_post(c, r[i], 8, 1 + 8 * i);
   }
   T("full-passes fixtures defer",
     deferred(c, p[0]) && deferred(c, p[1]) && deferred(c, p[2]));
   hk_resolve_deferred_oq_available(c);
   T("order: stores of passes without enough slots share one dispatch",
     ndispatched == 1 && dispatched[0].cs == p[2] && dispatched[0].writes == 24 &&
        !listed(c, p[0]) && !listed(c, p[1]) && r[0]->oq_stamp[3].handle == 0 &&
        r[1]->oq_stamp[3].handle == 0 && r[2]->oq_stamp[3].handle == 0);

   /* A later query reset waits on the last stream: both stores stay. */
   c = new_cmd();
   r[0] = add(c, false);
   p[0] = add_post(c, r[0], 1, 1);
   r[1] = add(c, false);
   p[1] = add_post(c, r[1], 1, 2);
   T("reset-after-two fixtures defer", deferred(c, p[0]) && deferred(c, p[1]));
   struct hk_cs *reset = add(c, true);
   reset->sync.dep[HK_SYNC_CDM].cut = p[1];
   hk_resolve_deferred_oq_available(c);
   T("order: a later reset keeps both stores in place",
     ndispatched == 2 && dispatched[0].cs == p[1] && dispatched[1].cs == p[0] &&
        r[0]->oq_stamp[3].handle == 0 && r[1]->oq_stamp[3].handle == 0);

   /* A later reset of the first query only: the later render still carries its
    * store, the first stays. */
   c = new_cmd();
   r[0] = add(c, false);
   p[0] = add_post(c, r[0], 1, 1);
   r[1] = add(c, false);
   p[1] = add_post(c, r[1], 1, 2);
   T("reset-first fixtures defer", deferred(c, p[0]) && deferred(c, p[1]));
   reset = add(c, true);
   reset->sync.dep[HK_SYNC_CDM].cut = p[0];
   hk_resolve_deferred_oq_available(c);
   T("order: a reset of the first query keeps only the first store",
     slot_is(r[1], 1, 2) && !listed(c, p[1]) && ndispatched == 1 &&
        dispatched[0].cs == p[0]);
}

/* Legacy G15 keeps recording order: while an earlier stream is
 * judged, the later deferred stream still waits on its later render. */
static void
test_order_forward(void)
{
   test_chip = AGX_CHIP_G15G;
   struct hk_cmd_buffer *c = new_cmd();
   struct hk_cs *r[3], *p[3];
   for (unsigned i = 0; i < 3; ++i) {
      r[i] = add(c, false);
      p[i] = add_post(c, r[i], 1, 1 + i);
   }
   T("forward: three passes defer", deferred(c, p[0]) && deferred(c, p[1]) && deferred(c, p[2]));
   hk_resolve_deferred_oq_available(c);
   T("forward: only the last render carries its store",
     r[0]->oq_stamp[3].handle == 0 && r[1]->oq_stamp[3].handle == 0 &&
        slot_is(r[2], 1, 3) && !listed(c, p[2]));
   T("forward: the earlier stores are dispatched in order",
     ndispatched == 2 && dispatched[0].cs == p[0] && dispatched[1].cs == p[1]);
   test_chip = AGX_CHIP_G17P;
}

static void
test_stamp_chips(void)
{
   struct agx_device *dev = &hk_cmd_buffer_device(new_cmd())->dev;
   const enum agx_chip always[] = {
      AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G,
      AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(always); ++i) {
      dev->chip = always[i];
      T("retirement stamps without a feature bit",
        hk_oq_render_stamps_supported(dev));
   }

   const enum agx_chip g15[] = {AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C};
   for (unsigned i = 0; i < ARRAY_SIZE(g15); ++i) {
      dev->chip = g15[i];
      dev->params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
      T("legacy G15 keeps the queued store",
        !hk_oq_render_stamps_supported(dev));
      dev->params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      T("native G15 with bit 30 uses retirement stamps",
        hk_oq_render_stamps_supported(dev));
   }

   dev->chip = AGX_CHIP_G14G;
   T("the feature alone cannot enable stamps",
     !hk_oq_render_stamps_supported(dev));

   /* A kernel that publishes render stamps at retirement enables them on
    * any chip, AGX2 included. */
   const enum agx_chip agx2[] = {AGX_CHIP_G13G, AGX_CHIP_G13X, AGX_CHIP_G14G,
                                 AGX_CHIP_G14X};
   for (unsigned i = 0; i < ARRAY_SIZE(agx2); ++i) {
      dev->chip = agx2[i];
      dev->params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
      T("AGX2 without retired render stamps keeps the queued store",
        !hk_oq_render_stamps_supported(dev));
      dev->params.features |= DRM_ASAHI_FEATURE_RETIRED_RENDER_STAMPS;
      T("AGX2 with retired render stamps uses them",
        hk_oq_render_stamps_supported(dev));
   }
}

static void
test_join_moves_query_access_ranges(void)
{
   /* Reverse join (hk_oq_joins path): earlier free render's store joins into
    * later full render's movable stream, preserving moved imm_write_query_ranges. */
   test_chip = AGX_CHIP_G17P;
   struct hk_cmd_buffer *c = new_cmd();
   struct hk_cs *r0 = add(c, false);
   struct hk_cs *p0 = add_post(c, r0, 1, 1);
   hk_cs_note_imm_write_query_range(p0, 42, 64, 8);
   struct hk_cs *r1 = add(c, false);
   fill_slots(r1, 200);
   struct hk_cs *p1 = add_post(c, r1, 1, 2);
   hk_cs_note_imm_write_query_range(p1, 42, 128, 8);
   T("join-rev-free: fixtures defer", deferred(c, p0) && deferred(c, p1));
   hk_resolve_deferred_oq_available(c);
   bool found_moved = false, found_local = false;
   if (ndispatched == 1 && dispatched[0].cs == p1) {
      util_dynarray_foreach(&p1->imm_write_query_ranges,
                            struct hk_query_access_range, r) {
         if (r->handle == 42 && r->start_B == 64 && r->end_B == 72)
            found_moved = true;
         if (r->handle == 42 && r->start_B == 128 && r->end_B == 136)
            found_local = true;
      }
   }
   T("join-rev-free: moved store query range survives on destination stream",
     ndispatched == 1 && dispatched[0].cs == p1 && found_moved && found_local);

   /* Reverse join (both full renders): earlier stream joins later movable one
    * and propagates imm_write_query_untracked. */
   c = new_cmd();
   r0 = add(c, false);
   fill_slots(r0, 100);
   p0 = add_post(c, r0, 1, 1);
   hk_cs_note_imm_write_query_range(p0, 55, 256, 8);
   p0->imm_write_query_untracked = true;
   r1 = add(c, false);
   fill_slots(r1, 200);
   p1 = add_post(c, r1, 1, 2);
   hk_cs_note_imm_write_query_range(p1, 55, 512, 8);
   T("join-rev-full: fixtures defer", deferred(c, p0) && deferred(c, p1));
   hk_resolve_deferred_oq_available(c);
   found_moved = found_local = false;
   if (ndispatched == 1 && dispatched[0].cs == p1) {
      util_dynarray_foreach(&p1->imm_write_query_ranges,
                            struct hk_query_access_range, r) {
         if (r->handle == 55 && r->start_B == 256 && r->end_B == 264)
            found_moved = true;
         if (r->handle == 55 && r->start_B == 512 && r->end_B == 520)
            found_local = true;
      }
   }
   T("join-rev-full: moved store query range and untracked flag survive",
     ndispatched == 1 && dispatched[0].cs == p1 && found_moved && found_local &&
        p1->imm_write_query_untracked);
}

static void
test_no_query_access_and_m5_reverse(void)
{
   /* M5 uses reverse resolution just like HAL200. */
   test_chip = AGX_CHIP_G17S;
   struct hk_cmd_buffer *c = new_cmd();
   struct hk_cs *r[3], *p[3];
   for (unsigned i = 0; i < 3; ++i) {
      r[i] = add(c, false);
      p[i] = add_post(c, r[i], 1, 1 + i);
   }
   T("m5-rev: three passes defer",
     deferred(c, p[0]) && deferred(c, p[1]) && deferred(c, p[2]));
   hk_resolve_deferred_oq_available(c);
   T("m5-rev: every render carries its own store",
     slot_is(r[0], 1, 1) && slot_is(r[1], 1, 2) && slot_is(r[2], 1, 3) &&
        ndispatched == 0 && !listed(c, p[0]) && !listed(c, p[1]) && !listed(c, p[2]));

   /* With COMPUTE_NO_QUERY_ACCESS, a barrier between renders or at CB tail
    * does not force a standalone LIBAGX_WRITE_U32S compute stream when the
    * render has free retirement stamp slots and the VDM dependency covers it. */
   c = new_cmd();
   hk_cmd_buffer_device(c)->dev.params.features |=
      DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct hk_cs *r1 = add(c, false);
   struct hk_cs *p1 = add_post(c, r1, 1, 11);
   T("nqa-r2r: post defers", deferred(c, p1));
   struct hk_cs *r2 = add(c, false);
   r2->sync.dep[HK_SYNC_VDM].cut = r1;
   r2->sync.dep[HK_SYNC_CDM].cut = p1;
   r2->sync.dep_ta[HK_SYNC_VDM].cut = r1;
   r2->sync.dep_ta[HK_SYNC_CDM].cut = p1;
   c->sync.req[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM].cut = r1;
   c->sync.req[util_logbase2(HK_SYNC_GFX)][HK_SYNC_CDM].cut = p1;
   hk_resolve_deferred_oq_available(c);
   T("nqa-r2r: stamps on render and drops post between renders",
     slot_is(r1, 1, 11) && !listed(c, p1) && ndispatched == 0 &&
        r2->sync.dep[HK_SYNC_VDM].cut == r1 && r2->sync.dep[HK_SYNC_CDM].cut == NULL);

   /* With COMPUTE_NO_QUERY_ACCESS, a later non-query compute waiting on render
    * still allows stamping; a later query-accessing compute keeps post. */
   c = new_cmd();
   hk_cmd_buffer_device(c)->dev.params.features |=
      DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   r1 = add(c, false);
   p1 = add_post(c, r1, 1, 12);
   T("nqa-cmp: post defers", deferred(c, p1));
   struct hk_cs *cmp = add(c, true);
   cmp->sync.dep[HK_SYNC_VDM].cut = r1;
   cmp->sync.dep[HK_SYNC_CDM].cut = p1;
   hk_resolve_deferred_oq_available(c);
   T("nqa-cmp: non-query compute allows render stamping",
     slot_is(r1, 1, 12) && !listed(c, p1) && ndispatched == 0 &&
        cmp->sync.dep[HK_SYNC_VDM].cut == r1 && cmp->sync.dep[HK_SYNC_CDM].cut == NULL);

   c = new_cmd();
   hk_cmd_buffer_device(c)->dev.params.features |=
      DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   r1 = add(c, false);
   p1 = add_post(c, r1, 1, 13);
   T("nqa-qcopy: post defers", deferred(c, p1));
   struct hk_cs *qcopy = add(c, true);
   qcopy->query_access = true;
   qcopy->sync.dep[HK_SYNC_VDM].cut = r1;
   qcopy->sync.dep[HK_SYNC_CDM].cut = p1;
   hk_resolve_deferred_oq_available(c);
   T("nqa-qcopy: query-accessing compute keeps post",
     r1->oq_stamp[1].handle == 0 && listed(c, p1) && ndispatched == 1 &&
        dispatched[0].cs == p1);

   /* With COMPUTE_NO_QUERY_ACCESS, inline pending OQ stamps at EndCommandBuffer
    * even when a tail barrier names the render. */
   c = new_cmd();
   hk_cmd_buffer_device(c)->dev.params.features |=
      DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   r1 = add_inline_render(c, 1);
   c->sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_VDM].cut = r1;
   hk_resolve_pending_oq_available(c);
   T("nqa-inline: tail barrier still stamps inline on render",
     slot_is(r1, 1, 1) && cs_allocs == 0 && !c->state.oq_pending_render);

   /* Without VDM coverage of render, a CDM-only waiter on post keeps post. */
   c = new_cmd();
   hk_cmd_buffer_device(c)->dev.params.features |=
      DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   r1 = add(c, false);
   p1 = add_post(c, r1, 1, 14);
   T("nqa-uncovered: post defers", deferred(c, p1));
   cmp = add(c, true);
   cmp->sync.dep[HK_SYNC_CDM].cut = p1;
   hk_resolve_deferred_oq_available(c);
   T("nqa-uncovered: CDM-only waiter without VDM edge keeps post",
     r1->oq_stamp[1].handle == 0 && listed(c, p1) && ndispatched == 1);

   test_chip = AGX_CHIP_G17P;
}

static void
test_retired_render_stamps_inline(void)
{
   /* An AGX2 kernel with RETIRED_RENDER_STAMPS publishes a render's stamps
    * before any later compute command starts: inline pending OQ stamps stay
    * on the render at EndCommandBuffer even when a tail barrier names it.
    * Without the bit the store is kept. */
   test_chip = AGX_CHIP_G14G;
   struct hk_cmd_buffer *c = new_cmd();
   const uint64_t saved_features = hk_cmd_buffer_device(c)->dev.params.features;
   hk_cmd_buffer_device(c)->dev.params.features =
      DRM_ASAHI_FEATURE_RETIRED_RENDER_STAMPS;
   struct hk_cs *r1 = add_inline_render(c, 1);
   c->sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_VDM].cut = r1;
   hk_resolve_pending_oq_available(c);
   T("rrs-inline: tail barrier still stamps inline on render",
     slot_is(r1, 1, 1) && cs_allocs == 0 && !c->state.oq_pending_render);

   c = new_cmd();
   hk_cmd_buffer_device(c)->dev.params.features = 0;
   r1 = add_inline_render(c, 1);
   c->sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_VDM].cut = r1;
   hk_resolve_pending_oq_available(c);
   T("rrs-inline: without the bit a tail barrier keeps the store",
     r1->oq_stamp[1].handle == 0 && !c->state.oq_pending_render);

   hk_cmd_buffer_device(c)->dev.params.features = saved_features;
   test_chip = AGX_CHIP_G17P;
}

static void
test_oq_post_gfx_stamp_kind(void)
{
   /* A post-graphics query availability stream gets HK_SYNC_STAMP: pipeline
    * barriers (even ALL_COMMANDS -> ALL_COMMANDS) do not stall subsequent
    * renders or computes behind it, while query commands still order after it
    * both in-CB and across CBs. */
   struct hk_cmd_buffer *cb1 = new_cmd();
   struct hk_cs *r1 = add_inline_render(cb1, 1);
   hk_sync_barrier(cb1, HK_SYNC_ALL, HK_SYNC_ALL);
   struct hk_cs *post = last_cs(cb1);
   T("post_gfx OQ availability carries HK_SYNC_STAMP only",
     post != r1 && post->oq_avail_deferred &&
        (post->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);

   struct hk_cs *r2 = add(cb1, false);
   T("subsequent render waits on r1, not post_gfx OQ availability",
     r2->sync.dep[HK_SYNC_VDM].cut == r1 &&
        r2->sync.dep[HK_SYNC_CDM].cut == NULL &&
        r2->sync.dep_ta[HK_SYNC_CDM].cut == NULL);

   struct hk_cs *comp = add(cb1, true);
   T("subsequent compute waits on r1, not post_gfx OQ availability",
     comp->sync.dep[HK_SYNC_VDM].cut == r1 &&
        comp->sync.dep[HK_SYNC_CDM].cut == NULL);

   /* Verify directly without an intervening compute stream that an in-CB
    * query command (copy / reset) still waits on HK_SYNC_STAMP post_gfx. */
   struct hk_cmd_buffer *cb_direct = new_cmd();
   struct hk_cs *rd = add_inline_render(cb_direct, 1);
   hk_sync_barrier(cb_direct, HK_SYNC_ALL, HK_SYNC_ALL);
   struct hk_cs *post_d = last_cs(cb_direct);
   struct hk_cs *rd2 = add(cb_direct, false);
   cb_direct->sync.kind_override = HK_SYNC_ALL;
   struct hk_cs *copy_d = hk_query_command_cs(cb_direct);
   if (!copy_d)
      abort();
   copy_d->stats.cmds++;
   cb_direct->sync.kind_override = 0;
   hk_cmd_buffer_end_compute(cb_direct);
   T("in-CB query command directly waits on HK_SYNC_STAMP post_gfx",
     rd2->sync.dep[HK_SYNC_CDM].cut == NULL &&
        copy_d->sync.dep[HK_SYNC_CDM].cut == post_d &&
        rd != rd2);

   /* Cross-CB submission: cb_a ends with post_gfx OQ + ALL_COMMANDS barrier;
    * cb_b runs a render (must NOT wait on post_gfx) and cb_c runs a query
    * command (MUST wait on post_gfx). */
   struct hk_cmd_buffer *cb_a = new_cmd();
   struct hk_cs *ra = add_inline_render(cb_a, 1);
   hk_sync_barrier(cb_a, HK_SYNC_ALL, HK_SYNC_ALL);
   struct hk_cs *post_a = last_cs(cb_a);
   hk_resolve_deferred_oq_available(cb_a);

   struct hk_cmd_buffer *cb_b = new_cmd();
   struct hk_cs *rb = add(cb_b, false);

   struct hk_cmd_buffer *cb_c = new_cmd();
   cb_c->sync.kind_override = HK_SYNC_ALL;
   struct hk_cs *copy_c = hk_query_command_cs(cb_c);
   if (!copy_c)
      abort();
   copy_c->stats.cmds++;
   cb_c->sync.kind_override = 0;
   hk_cmd_buffer_end_compute(cb_c);

   struct hk_queue q = {0};
   q.sync.exact_prior = true;
   struct hk_cmd_buffer *cbs[] = {cb_a, cb_b, cb_c};
   T("cross-CB resolve succeeds",
     hk_sync_resolve_submit(&q, cbs, ARRAY_SIZE(cbs), false, false, 0, NULL));
   T("cross-CB render waits on ra, not post_a",
     rb->sync.resolved.barrier[HK_SYNC_VDM] == ra->sync.resolved.index &&
        rb->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        rb->sync.resolved.prior[HK_SYNC_CDM] == 0);
   T("cross-CB query command waits on post_a",
     copy_c->sync.resolved.barrier[HK_SYNC_CDM] == post_a->sync.resolved.index);
}

static void
test_oq_post_gfx_heap_promotion(void)
{
   /* When a render pass opens post_gfx for query availability (HK_SYNC_STAMP)
    * and a later draw in the same pass uses the geometry heap,
    * hk_sync_heap_used() promotes post_gfx to HK_SYNC_GFX so subsequent
    * barriers and heap passes wait for the heap reset. */
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *r1 = add_inline_render(cmd, 1);
   cmd->current_cs.gfx = r1;
   hk_flush_oq_pending(cmd);
   struct hk_cs *post = cmd->current_cs.post_gfx;
   T("heap promotion setup: post_gfx starts as HK_SYNC_STAMP",
     post != NULL && (post->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);

   hk_sync_heap_used(cmd);
   T("hk_sync_heap_used promotes post_gfx to HK_SYNC_GFX | HK_SYNC_GFX_MEM",
     (post->sync.kind & HK_SYNC_GFX) != 0 &&
        (post->sync.kind & HK_SYNC_GFX_MEM) != 0 &&
        cmd->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_CDM] == post);

   cmd->current_cs.gfx = NULL;
   cmd->current_cs.post_gfx = NULL;
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
   struct hk_cs *r2 = add(cmd, false);
   T("subsequent render after promoted heap post_gfx waits on post_gfx",
     r2->sync.dep[HK_SYNC_CDM].cut == post);
}

static void
test_event_retirement_stamping(void)
{
   /* 1. Render followed by vkCmdSetEvent2 on G17P with COMPUTE_NO_QUERY_ACCESS:
    *    event rides on the render's vertex-end retirement slot (slot 1) with
    *    no standalone CDM stream, and a subsequent render barrier does not
    *    acquire a CDM wait. */
   {
      test_chip = AGX_CHIP_G17P;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r1 = add(cmd, false);
      uint64_t status = 0;
      struct agx_va va = {.addr = 0x30000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = {
         .base.type = VK_OBJECT_TYPE_EVENT,
         .bo = &bo,
         .ts_handle = 42,
         .ts_offset_B = 16,
         .addr = va.addr,
         .status = &status,
      };
      const VkMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
      };
      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &bar,
      };
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&event),
                      &info);

      T("stamped render SetEvent creates no extra CDM stream",
        last_cs(cmd) == r1 && r1->oq_stamp[1].handle == 42 &&
           r1->oq_stamp[1].offset_B == 16 && !r1->oq_stamp[3].handle);
      T("stamped render SetEvent records HK_SYNC_STAMP without poisoning kind",
        cmd->sync.last[util_logbase2(HK_SYNC_STAMP)][HK_SYNC_VDM] == r1 &&
           !(r1->sync.kind & HK_SYNC_STAMP));

      /* Follow with a pipeline barrier and second render: zero CDM dependency. */
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
      struct hk_cs *r2 = add(cmd, false);
      T("render after stamped SetEvent has no CDM stall",
        r2->sync.dep[HK_SYNC_CDM].cut == NULL);

      /* Follow with ResetEvent(TOP_OF_PIPE): must wait on r1 and record query
       * access range covering the stamped slot. */
      hk_CmdResetEvent2(hk_cmd_buffer_to_handle(cmd),
                        hk_event_to_handle(&event),
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
      struct hk_cs *reset_cs = last_cs(cmd);
      T("ResetEvent after stamped render waits on render and notes query range",
        reset_cs != r2 && reset_cs->type == HK_CS_CDM &&
           reset_cs->sync.dep[HK_SYNC_VDM].cut == r1 &&
           reset_cs->query_access_ranges.size ==
              sizeof(struct hk_query_access_range));
   }

   /* 2. Compute followed by vkCmdSetEvent2 on G17P. The open compute stream
    *    takes the status store itself: no stream of its own and no
    *    retirement stamp, which the kernel would publish on the host only
    *    once the command retired. A closed stream carries the event on its
    *    ts.end and does not set untracked query access. */
   for (unsigned open = 0; open < 2; ++open) {
      test_chip = AGX_CHIP_G17P;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *c1 = add(cmd, true);
      c1->stats.cmds = 1;
      if (open)
         cmd->current_cs.cs = c1;
      uint64_t status = 0;
      struct agx_va va = {.addr = 0x40000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = {
         .base.type = VK_OBJECT_TYPE_EVENT,
         .bo = &bo,
         .ts_handle = 77,
         .ts_offset_B = 24,
         .addr = va.addr,
         .status = &status,
      };
      const VkMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      };
      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &bar,
      };
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&event),
                      &info);

      if (open) {
         T("compute SetEvent stores the status in the open stream",
           nstreams(cmd) == 1 && cmd->current_cs.cs == c1 &&
              c1->stats.cmds == 2 && !c1->timestamp.end.handle &&
              c1->query_access_untracked);
         continue;
      }

      T("stamped compute SetEvent attaches to a closed stream's ts.end",
        nstreams(cmd) == 1 && cmd->current_cs.cs == NULL &&
           c1->stats.cmds == 1 && c1->timestamp.end.handle == 77 &&
           c1->timestamp.end.offset_B == 24 && !c1->query_access_untracked);

      /* WaitEvents2 on the stamped event records no stream of its own. */
      const VkEvent eh = hk_event_to_handle(&event);
      hk_CmdWaitEvents2(hk_cmd_buffer_to_handle(cmd), 1, &eh, &info);
      T("WaitEvents2 on stamped compute records no stream",
        nstreams(cmd) == 1 && !c1->query_access_ranges.size);
   }

   /* 3. Fallback when all three render retirement slots are already taken. */
   {
      test_chip = AGX_CHIP_G17P;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r1 = add(cmd, false);
      r1->oq_stamp[0] = (struct agx_timestamp_req){.handle = 1, .offset_B = 0};
      r1->oq_stamp[1] = (struct agx_timestamp_req){.handle = 1, .offset_B = 8};
      r1->oq_stamp[2] = (struct agx_timestamp_req){.handle = 1, .offset_B = 16};
      uint64_t status = 0;
      struct agx_va va = {.addr = 0x50000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = {
         .base.type = VK_OBJECT_TYPE_EVENT,
         .bo = &bo,
         .ts_handle = 99,
         .ts_offset_B = 32,
         .addr = va.addr,
         .status = &status,
      };
      const VkMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      };
      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &bar,
      };
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&event),
                      &info);
      struct hk_cs *ev_cs = last_cs(cmd);
      T("full render slots fall back to CDM event write without using slot 3",
        ev_cs != r1 && ev_cs->type == HK_CS_CDM && !r1->oq_stamp[3].handle &&
           ev_cs->sync.dep[HK_SYNC_VDM].cut == r1);
   }

   /* 4. M5 stamped render SetEvent + ResetEvent clears both 32-bit halves of
    *    the 64-bit event slot so upper timestamp bits cannot stick. */
   {
      test_chip = AGX_CHIP_G17G;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r1 = add(cmd, false);
      uint64_t status = 0;
      struct agx_va va = {.addr = 0x60000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = {
         .base.type = VK_OBJECT_TYPE_EVENT,
         .bo = &bo,
         .ts_handle = 55,
         .ts_offset_B = 8,
         .addr = va.addr,
         .status = &status,
      };
      const VkMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
      };
      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &bar,
      };
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&event),
                      &info);
      T("M5 stamped render SetEvent attaches to slot 1",
        last_cs(cmd) == r1 && r1->oq_stamp[1].handle == 55 &&
           r1->oq_stamp[1].offset_B == 8);

      hk_CmdResetEvent2(hk_cmd_buffer_to_handle(cmd),
                        hk_event_to_handle(&event),
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
      struct hk_cs *reset_cs = last_cs(cmd);
      T("M5 ResetEvent writes both 32-bit halves and notes query range",
        reset_cs != r1 && reset_cs->type == HK_CS_CDM &&
           reset_cs->stats.cmds == 3 &&
           reset_cs->sync.dep[HK_SYNC_VDM].cut == r1 &&
           reset_cs->query_access_ranges.size ==
              sizeof(struct hk_query_access_range));
      T("M5 ResetEvent counts itself behind both",
        counted_at == event.addr + sizeof(uint64_t) &&
           cmds_ahead_of_count == 2);
      T("M5 ResetEvent flushes the count for the host",
        flushed == reset_cs && memory_flushes == flushes_ahead_of_count + 1);
   }
}

static struct hk_event
test_event(uint64_t *status, struct agx_bo *bo, uint32_t handle,
           uint32_t offset_B)
{
   return (struct hk_event){
      .base.type = VK_OBJECT_TYPE_EVENT,
      .bo = bo,
      .ts_handle = handle,
      .ts_offset_B = offset_B,
      .addr = bo->va->addr + offset_B,
      .status = status,
   };
}

static void
set_event(struct hk_cmd_buffer *cmd, struct hk_event *event,
          VkPipelineStageFlags2 src)
{
   const VkMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &bar,
   };
   hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(event),
                   &info);
}

static struct agx_timestamp_req
ts_query(uint32_t q)
{
   return (struct agx_timestamp_req){
      .addr = 0x90000 + 8 * q, .handle = 3, .offset_B = 8 * q};
}

/* An event's retirement stamp is no timestamp query: a later
 * vkCmdWriteTimestamp2 never copies it. The copy would read address zero
 * (the event request carries no address), and a reset of the event could
 * clear the word before the copy read it. vkCmdCopyQueryPoolResults records
 * into a query stream (hk_query_command_cs()) that waits for the whole
 * prefix, query resets included, so the timestamp after the event is
 * otherwise covered by that stream's end stamp (stamp_covered()). The query
 * stream is closed before the event, which an open stream would instead
 * store itself (hk_sync_stamp_event()). */
static void
test_event_stamp_not_copied(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G17P, AGX_CHIP_G17G};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         /* 0: as recorded on a kernel that publishes stamps on the host;
          * 1: the same, with host publication cleared once the event is
          * stamped, so the event guard alone refuses the copy; 2: control. */
         for (unsigned variant = 0; variant < 3; ++variant) {
            const bool isolate = variant == 1, control = variant == 2;
            test_chip = chips[c];
            struct hk_cmd_buffer *cmd = new_cmd();
            /* The control copies a stamp, which only kernels that do not
             * publish stamps on the host allow; the event path needs
             * COMPUTE_NO_QUERY_ACCESS. */
            hk_cmd_buffer_device(cmd)->dev.params.features |=
               (control ? 0 : DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS) |
               (exact ? DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS : 0);
            allow_copies = true;
            recorded_copies = null_copies = 0;

            /* vkCmdWriteTimestamp2(q0), vkCmdCopyQueryPoolResults(q0) */
            hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    ts_query(0));
            cmd->sync.kind_override = HK_SYNC_ALL;
            struct hk_cs *copy = hk_query_command_cs(cmd);
            copy->stats.cmds++;
            cmd->sync.kind_override = 0;

            uint64_t status = 0;
            struct agx_va va = {.addr = 0x70000};
            struct agx_bo bo = {.va = &va};
            struct hk_event event = test_event(&status, &bo, 61, 40);
            if (control) {
               /* The same sequence with a timestamp in place of the event:
                * the next timestamp copies it, so the fixture reaches the
                * coalescing path. */
               hk_sync_write_timestamp(
                  cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ts_query(4));
               hk_sync_write_timestamp(
                  cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ts_query(5));
               T("control: a timestamp after a query copy coalesces",
                 copy->timestamp.end.addr == ts_query(4).addr &&
                    cmd->sync.stamp_copy_count == 1 &&
                    cmd->sync.stamp_copies[0].src.addr == ts_query(4).addr);
               hk_sync_flush_stamp_copies(cmd);
               T("control: the copy reads the query", recorded_copies == 1 &&
                                                         !null_copies);
               continue;
            }

            hk_cmd_buffer_end_compute(cmd);
            set_event(cmd, &event, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            T("event rides on the query copy stream's end stamp",
              copy->timestamp.end.handle == 61 && !copy->timestamp.end.addr);
            if (isolate)
               hk_cmd_buffer_device(cmd)->dev.params.features &=
                  ~DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;

            hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    ts_query(5));
            const bool pending_null =
               cmd->sync.stamp_copy_count &&
               !cmd->sync.stamp_copies[0].src.addr;
            hk_sync_flush_stamp_copies(cmd);
            struct hk_cs *ts = last_cs(cmd);
            T("timestamp after a stamped event never copies address zero",
              !pending_null && null_copies == 0 && recorded_copies == 0);
            T("timestamp after a stamped event gets a command of its own",
              ts != copy && ts->type == HK_CS_CDM &&
                 ts->timestamp.end.addr == ts_query(5).addr &&
                 !ts->timestamp.end.event);

            /* A second timestamp: where the kernel publishes stamps on the
             * host it gets a carrier of its own too, as a copy of the first
             * would wait for it to retire; otherwise it copies the
             * timestamp query's stamp (never the event's). */
            hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    ts_query(6));
            struct hk_cs *ts2 = last_cs(cmd);
            if (isolate) {
               T("event guard alone: a later timestamp copies the query stamp",
                 cmd->sync.stamp_copy_count == 1 && ts2 == ts &&
                    cmd->sync.stamp_copies[0].src.addr == ts_query(5).addr);
            } else {
               T("a later timestamp gets a carrier of its own",
                 !cmd->sync.stamp_copy_count && ts2 != ts &&
                    ts2->timestamp.end.addr == ts_query(6).addr);
            }
            hk_sync_flush_stamp_copies(cmd);
            T("no copy reads address zero",
              recorded_copies == (isolate ? 1u : 0u) && !null_copies);
         }
      }
   }
   allow_copies = false;
}

/* The kernel publishes a render's timestamps in slot order. An event set
 * after a timestamp query on the same render rides only on a later slot, so
 * a host that sees the event set also sees the query. */
static void
test_event_after_render_query(void)
{
   uint64_t status = 0;
   struct agx_va va = {.addr = 0x80000};
   struct agx_bo bo = {.va = &va};

   /* Fragment-end timestamp query (slot 3), then SetEvent: no free later
    * slot, so a compute stream writes the status after the render. */
   {
      test_chip = AGX_CHIP_G17P;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r = add(cmd, false);
      hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                              ts_query(1));
      T("fragment-end query rides on the render",
        last_cs(cmd) == r && r->timestamp.end.addr == ts_query(1).addr);

      struct hk_event event = test_event(&status, &bo, 62, 48);
      set_event(cmd, &event, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
      struct hk_cs *ev = last_cs(cmd);
      bool in_render = false;
      for (unsigned i = 0; i < 4; ++i)
         in_render |= r->oq_stamp[i].handle == 62;
      T("event after a fragment-end query takes no render slot",
        !in_render && ev != r && ev->type == HK_CS_CDM &&
           ev->sync.dep[HK_SYNC_VDM].cut == r &&
           ev->query_access_untracked);
   }

   /* Vertex-end timestamp query (slot 1): the event takes fragment start. */
   {
      test_chip = AGX_CHIP_G17P;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r = add(cmd, false);
      r->timestamp.vtx_end = ts_query(2);
      struct hk_event event = test_event(&status, &bo, 63, 56);
      set_event(cmd, &event, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
      T("event after a vertex-end query takes fragment start",
        last_cs(cmd) == r && r->oq_stamp[2].handle == 63 &&
           !r->oq_stamp[0].handle && !r->oq_stamp[1].handle);
   }

   /* Occlusion availability in fragment start (slot 2): only slot 3 is
    * later, which the event never takes. */
   {
      test_chip = AGX_CHIP_G17P;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r = add(cmd, false);
      r->oq_stamp[2] = (struct agx_timestamp_req){.handle = 4, .offset_B = 8};
      struct hk_event event = test_event(&status, &bo, 64, 64);
      set_event(cmd, &event, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
      T("event after fragment-start availability takes no render slot",
        last_cs(cmd) != r && !r->oq_stamp[0].handle &&
           !r->oq_stamp[1].handle && !r->oq_stamp[3].handle);
   }

   /* SetEvent, a fragment-end query, SetEvent again: the second set must not
    * reuse the event's earlier slot. */
   {
      test_chip = AGX_CHIP_G17P;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r = add(cmd, false);
      struct hk_event event = test_event(&status, &bo, 65, 72);
      set_event(cmd, &event, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
      T("first set rides on vertex end",
        last_cs(cmd) == r && r->oq_stamp[1].handle == 65);
      hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                              ts_query(3));
      set_event(cmd, &event, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
      struct hk_cs *ev = last_cs(cmd);
      T("set again after a fragment-end query writes from compute",
        r->timestamp.end.addr == ts_query(3).addr && ev != r &&
           ev->type == HK_CS_CDM && ev->sync.dep[HK_SYNC_VDM].cut == r);
   }
}

/* vkCmdSetEvent2 is ordered after its whole first scope, earlier submissions
 * included (Vulkan 1.4, 7.4.2). On an exact-prior queue that dependency on an
 * earlier submission's compute work reaches the kernel only as the carrier's
 * prior ordinal, and a primary-queue submission waits for the sibling kernel
 * queues only when some command names such a prior (hk_drm_sibling_prefix(),
 * sib_earlier). Submission A's long dispatch ran on a sibling; submission B
 * records an independent dispatch and sets the event after it. The event rides
 * on that dispatch's end stamp, which must keep naming A's dispatch: unlike a
 * timestamp, an event carrier keeps the same-CDM dependency. While the
 * dispatch's stream is open, the stream takes the status store instead, under
 * the same dependency. */
static void
test_event_carrier_keeps_prior_submission(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G17P, AGX_CHIP_G17G};
   const unsigned compute_k = util_logbase2(HK_SYNC_COMPUTE);
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      /* 0: a closed dispatch stream, 1: a render, 2: the open dispatch
       * stream, which takes the status store instead of the stamp. */
      for (unsigned variant = 0; variant < 3; ++variant) {
         const bool render = variant == 1, open = variant == 2;
         test_chip = chips[c];
         struct hk_cmd_buffer *cmd = new_cmd();
         hk_cmd_buffer_device(cmd)->dev.params.features |=
            DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS |
            DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
         struct hk_cs *carrier = add(cmd, !render);
         if (!render)
            carrier->stats.cmds = 1;
         if (open)
            cmd->current_cs.cs = carrier;

         uint64_t status = 0;
         struct agx_va va = {.addr = 0xa0000};
         struct agx_bo bo = {.va = &va};
         struct hk_event event = test_event(&status, &bo, 71, 8);
         set_event(cmd, &event,
                   render ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
                          : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
         if (open) {
            T("event store joins the open dispatch stream",
              nstreams(cmd) == 1 && carrier->stats.cmds == 2 &&
                 !carrier->timestamp.end.handle);
         } else {
            const bool stamped =
               nstreams(cmd) == 1 &&
               (render ? carrier->oq_stamp[1].handle == 71
                       : carrier->timestamp.end.handle == 71);
            T("event rides on the dispatch or render end stamp", stamped);
         }

         /* Submission A: ten compute commands, its dispatch the last. */
         struct hk_queue q = {0};
         q.sync.exact_prior = true;
         q.sync.submitted[HK_SYNC_CDM] = 10;
         q.sync.last_absolute[compute_k][HK_SYNC_CDM] = 10;
         struct hk_cmd_buffer *cbs[] = {cmd};
         T("event carrier submission resolves",
           hk_sync_resolve_submit(&q, cbs, 1, false, false, 0, NULL));
         T(render ? "render event carrier names the earlier dispatch"
         : open   ? "dispatch stream with the event store names the earlier "
                    "dispatch"
                  : "compute event carrier names the earlier dispatch",
           carrier->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
              carrier->sync.resolved.prior[HK_SYNC_CDM] == 10);
      }
   }
}

static void
test_oq_narrow_sync_and_compute_fold(void)
{
   /* 1. Pure HK_SYNC_STAMP post_gfx does not acquire HK_SYNC_GFX_MEM and
    *    single-render OQ availability does not wait on unrelated compute or
    *    transfer barrier requirements, while still waiting on its render. */
   {
      test_chip = AGX_CHIP_G17S;
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *c0 = add(cmd, true);
      /* Unrelated compute->compute barrier: must not stall single-render OQ. */
      hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      struct hk_cs *r1 = add_inline_render(cmd, 1);
      hk_flush_oq_pending(cmd);
      struct hk_cs *post = last_cs(cmd);
      T("post_gfx OQ availability excludes HK_SYNC_GFX_MEM",
        post != r1 && (post->sync.kind & HK_SYNC_GFX_MEM) == 0 &&
           (post->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);
      T("single-render OQ post_gfx waits on render without unrelated compute req",
        post->sync.dep[HK_SYNC_VDM].cut == r1 &&
           post->sync.dep[HK_SYNC_CDM].cut == NULL && c0 != NULL);
   }

   /* 1b. A buffer marker recorded into that stream is transfer work: the
    *     stream then takes the recorded compute->transfer requirement too. */
   {
      test_chip = AGX_CHIP_G17S;
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *c0 = add(cmd, true);
      hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_XFER);
      struct hk_cs *r1 = add_inline_render(cmd, 1);
      hk_flush_oq_pending(cmd);
      struct hk_cs *post = last_cs(cmd);
      T("marker setup: narrow post_gfx skips the transfer requirement",
        post != r1 && post->sync.dep[HK_SYNC_CDM].cut == NULL);
      hk_sync_note_marker_stream(cmd, post, 0);
      T("marker in the post_gfx stream waits on the compute->transfer barrier",
        post->sync.dep[HK_SYNC_CDM].cut == c0 &&
           post->sync.dep[HK_SYNC_VDM].cut == r1 &&
           (post->sync.kind & HK_SYNC_XFER));
   }

   /* 2. Non-stampable (>3 OQs) post_gfx folds into a following non-query
    *    compute stream that already waits on the render (eliminating a
    *    standalone write_u32s CDM stream). */
   {
      test_chip = AGX_CHIP_G17S;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r1 = add(cmd, false);
      struct hk_cs *post = add_post(cmd, r1, 4, false);
      if (!hk_defer_oq_available(cmd, post))
         abort();
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
      struct hk_cs *cull = add(cmd, true);
      cull->stats.cmds++;

      T("fold setup: render + deferred post + culling compute",
        nstreams(cmd) == 3 && post->oq_avail_deferred &&
           cull->sync.dep[HK_SYNC_VDM].cut == r1);

      ndispatched = 0;
      hk_resolve_deferred_oq_available(cmd);
      T("non-stampable OQ post_gfx folded into following compute stream",
        nstreams(cmd) == 2 && ndispatched == 1 && dispatched[0].cs == cull &&
           dispatched[0].writes == 4 &&
           (cull->sync.kind & HK_SYNC_STAMP) != 0 &&
           cmd->sync.last[util_logbase2(HK_SYNC_STAMP)][HK_SYNC_CDM] == cull);
   }

   /* 2b. G18G negative: precompiled helpers rotate off any occupied compute
    *     stream (stats.cmds > 0) onto a new tail stream, so G18G must never
    *     fold deferred OQ post_gfx into a following occupied compute stream
    *     (even when unsealed), whether the post_gfx is non-stampable (>3 OQs)
    *     or kept due to a later query consumer. */
   for (unsigned kept_by_consumer = 0; kept_by_consumer < 2;
        ++kept_by_consumer) {
      test_chip = AGX_CHIP_G18G;
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *r1 = add(cmd, false);
      const unsigned nq = kept_by_consumer ? 1 : 4;
      struct hk_cs *post = add_post(cmd, r1, nq, false);
      if (!hk_defer_oq_available(cmd, post))
         abort();
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
      struct hk_cs *prepass = add(cmd, true);
      prepass->stats.cmds = 2;
      if (kept_by_consumer) {
         struct hk_cs *qcopy = add(cmd, true);
         qcopy->stats.cmds = 1;
         qcopy->query_access = true;
         qcopy->sync.dep[HK_SYNC_VDM].cut = r1;
         qcopy->sync.dep[HK_SYNC_CDM].cut = prepass;
      }

      ndispatched = 0;
      hk_resolve_deferred_oq_available(cmd);
      T(kept_by_consumer
           ? "G18G: kept OQ post_gfx does not fold into occupied compute before query consumer"
           : "G18G: non-stampable OQ post_gfx does not fold into occupied compute",
        nstreams(cmd) == (kept_by_consumer ? 4u : 3u) &&
           listed(cmd, post) && ndispatched == 1 &&
           dispatched[0].cs == post && dispatched[0].writes == nq &&
           !prepass->imm_writes.size &&
           (prepass->sync.kind & HK_SYNC_STAMP) == 0);
   }

   /* 3. Negative: a following query-access compute stream must NOT absorb
    *    post_gfx (it may read query results/availability before its tail). */
   {
      test_chip = AGX_CHIP_G17S;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r1 = add(cmd, false);
      struct hk_cs *post = add_post(cmd, r1, 4, false);
      if (!hk_defer_oq_available(cmd, post))
         abort();
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
      struct hk_cs *qcopy = add(cmd, true);
      qcopy->stats.cmds++;
      qcopy->query_access = true;
      (void)r1;

      ndispatched = 0;
      hk_resolve_deferred_oq_available(cmd);
      T("query-access compute stream keeps post_gfx standalone",
        nstreams(cmd) == 3 && ndispatched == 1 && dispatched[0].cs == post &&
           dispatched[0].writes == 4);
   }

   /* 4. Negative: a following compute stream that does NOT wait on the render
    *    must NOT absorb post_gfx. */
   {
      test_chip = AGX_CHIP_G17S;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r1 = add(cmd, false);
      struct hk_cs *post = add_post(cmd, r1, 4, false);
      if (!hk_defer_oq_available(cmd, post))
         abort();
      struct hk_cs *indep = add(cmd, true);
      indep->stats.cmds++;
      (void)r1;

      ndispatched = 0;
      hk_resolve_deferred_oq_available(cmd);
      T("independent compute stream not waiting on render does not absorb post_gfx",
        nstreams(cmd) == 3 && ndispatched == 1 && dispatched[0].cs == post &&
           dispatched[0].writes == 4);
   }
}

static bool
cs_has_query_range(const struct hk_cs *cs, uint32_t handle, uint64_t start_B,
                   uint64_t size_B)
{
   util_dynarray_foreach(&cs->query_access_ranges, struct hk_query_access_range,
                         r) {
      if (r->handle == handle && r->start_B == start_B &&
          r->end_B == start_B + size_B)
         return true;
   }
   return false;
}

static void
test_event_stream_rotation_tracking(void)
{
   /* 1. Native AGX3 event fill rotating cmd->current_cs.cs (e.g. attachment
    *    cap or M5 SCS window split) records untracked query access and the
    *    event slot range on the rotated stream. */
   {
      test_chip = AGX_CHIP_G16G;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *c1 = add(cmd, true);
      c1->stats.cmds = 1;
      cmd->current_cs.cs = c1;

      uint64_t status = 0;
      struct agx_va va = {.addr = 0xb1000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = test_event(&status, &bo, 89, 40);

      rotate_on_fill = true;
      hk_CmdResetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&event),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      struct hk_cs *c2 = cmd->current_cs.cs;
      T("native AGX3 event fill rotation notes query tracking on rotated stream",
        c2 != NULL && c2 != c1 && c2->stats.cmds == 2 &&
           c2->query_access_untracked &&
           cs_has_query_range(c2, 89, 40, sizeof(uint64_t)) &&
           !c1->query_access_untracked && !c1->query_access_ranges.size);
   }

   /* 2. Non-native-AGX3 64-bit stamped event reset (upper word then lower
    *    word, as on G18G where the first precomp write seals the stream)
    *    rotating between the two hk_queue_write() calls records query
    *    tracking on both streams that wrote the event slot. */
   {
      test_chip = AGX_CHIP_G18G;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *c1 = add(cmd, true);
      c1->stats.cmds = 1;
      cmd->current_cs.cs = c1;

      uint64_t status = 0;
      struct agx_va va = {.addr = 0xb2000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = test_event(&status, &bo, 90, 48);

      rotate_on_queue_write_call = 2;
      hk_CmdResetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&event),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      struct hk_cs *c2 = cmd->current_cs.cs;
      T("two-word event reset rotation notes query tracking on both streams",
        c2 != NULL && c2 != c1 && c1->stats.cmds == 2 && c2->stats.cmds == 2 &&
           c1->query_access_untracked &&
           cs_has_query_range(c1, 90, 48, sizeof(uint64_t)) &&
           c2->query_access_untracked &&
           cs_has_query_range(c2, 90, 48, sizeof(uint64_t)));
   }

   /* 3. Unstamped event write rotating inside hk_queue_write() with a
    *    non-empty source scope sets query_access_untracked on the rotated
    *    stream rather than only the pre-rotation stream. */
   {
      test_chip = AGX_CHIP_G18G;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *c1 = add(cmd, true);
      c1->stats.cmds = 1;
      cmd->current_cs.cs = c1;

      uint64_t status = 0;
      struct agx_va va = {.addr = 0xb2800};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = test_event(&status, &bo, 0, 0);

      rotate_on_queue_write_call = 1;
      hk_CmdResetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&event),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      struct hk_cs *c2 = cmd->current_cs.cs;
      T("unstamped event write rotation marks rotated stream untracked",
        c2 != NULL && c2 != c1 && c2->stats.cmds == 2 &&
           c2->query_access_untracked && !c1->query_access_untracked);
   }

   /* A launch of a reset seals its stream, as the one that fills it does on
    * G18G. The next stream waits on that one: the upper half of the status is
    * cleared before the lower half, that before the reset is counted, and the
    * count is flushed for the host. */
   static const struct {
      const char *name;
      unsigned store;
      bool count;
      unsigned cmds[2];
   } seals[] = {
      {"two-word event reset waits on the stream its first word sealed",
       1,
       false,
       {2, 2}},
      {"reset count rotation notes query tracking on both streams",
       2,
       false,
       {3, 1}},
      {"flush of the reset count waits on the stream the count sealed",
       0,
       true,
       {4, 0}},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(seals); ++i) {
      test_chip = AGX_CHIP_G18G;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *c1 = add(cmd, true);
      c1->stats.cmds = 1;
      cmd->current_cs.cs = c1;

      uint64_t status = 0;
      struct agx_va va = {.addr = 0xb2c00};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = test_event(&status, &bo, 92, 64);

      counted_at = 0;
      seal_on_queue_write_call = seals[i].store;
      seal_on_count = seals[i].count;
      hk_CmdResetEvent2(hk_cmd_buffer_to_handle(cmd),
                        hk_event_to_handle(&event),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      struct hk_cs *c2 = cmd->current_cs.cs;
      T(seals[i].name, c2 != NULL && c2 != c1 && nstreams(cmd) == 2 &&
                          c1->g18_dispatch_sealed && !c2->g18_dispatch_sealed &&
                          c2->sync.dep[HK_SYNC_CDM].cut == c1 &&
                          c1->stats.cmds == seals[i].cmds[0] &&
                          c2->stats.cmds == seals[i].cmds[1] &&
                          counted_at == event.addr + sizeof(uint64_t) &&
                          flushed == c2 &&
                          memory_flushes == flushes_ahead_of_count + 1 &&
                          c1->query_access_untracked &&
                          cs_has_query_range(c1, 92, 64, sizeof(uint64_t)) &&
                          c2->query_access_untracked &&
                          cs_has_query_range(c2, 92, 64, sizeof(uint64_t)));
   }

   test_chip = AGX_CHIP_G17P;
}

static void
test_oq_query_range_and_event_guards(void)
{
   /* 1. Under COMPUTE_NO_QUERY_ACCESS, a following compute stream with tracked
    *    query_access_ranges (e.g. a timestamp copy or stamped event stream)
    *    waiting on the render/post must keep post_gfx standalone rather than
    *    stamping the render. */
   {
      test_chip = AGX_CHIP_G17S;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r1 = add(cmd, false);
      struct hk_cs *p1 = add_post(cmd, r1, 1, 21);
      T("nqa-qrange: post defers", deferred(cmd, p1));
      struct hk_cs *qrange = add(cmd, true);
      qrange->stats.cmds = 1;
      qrange->sync.dep[HK_SYNC_VDM].cut = r1;
      qrange->sync.dep[HK_SYNC_CDM].cut = p1;
      hk_cmd_note_query_range(cmd, qrange, 77, 16, sizeof(uint64_t));

      ndispatched = 0;
      hk_resolve_deferred_oq_available(cmd);
      T("nqa-qrange: compute stream with query_access_ranges keeps post",
        r1->oq_stamp[1].handle == 0 && listed(cmd, p1) && ndispatched == 1 &&
           dispatched[0].cs == p1);
   }

   /* 2. Pending imm_write_query_ranges or imm_write_query_untracked on a
    *    following compute stream likewise keeps post_gfx standalone. */
   for (unsigned untracked = 0; untracked < 2; ++untracked) {
      test_chip = AGX_CHIP_G17S;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r1 = add(cmd, false);
      struct hk_cs *p1 = add_post(cmd, r1, 1, 22 + untracked);
      T("nqa-immq: post defers", deferred(cmd, p1));
      struct hk_cs *immq = add(cmd, true);
      immq->stats.cmds = 1;
      immq->sync.dep[HK_SYNC_VDM].cut = r1;
      immq->sync.dep[HK_SYNC_CDM].cut = p1;
      if (untracked)
         immq->imm_write_query_untracked = true;
      else
         hk_cmd_note_imm_write_query_range(cmd, immq, 78, 24, sizeof(uint64_t));

      ndispatched = 0;
      hk_resolve_deferred_oq_available(cmd);
      T(untracked ? "nqa-immq: imm_write_query_untracked keeps post"
                  : "nqa-immq: imm_write_query_ranges keeps post",
        r1->oq_stamp[1].handle == 0 && listed(cmd, p1) && ndispatched == 1 &&
           dispatched[0].cs == p1);
   }

   /* 3. Non-stampable (>3 OQs) post_gfx must NOT fold into (or past) a
    *    following compute stream with tracked query_access_ranges. */
   {
      test_chip = AGX_CHIP_G17S;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r1 = add(cmd, false);
      struct hk_cs *post = add_post(cmd, r1, 4, false);
      if (!hk_defer_oq_available(cmd, post))
         abort();
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
      struct hk_cs *qrange = add(cmd, true);
      qrange->stats.cmds = 1;
      hk_cmd_note_query_range(cmd, qrange, 79, 32, sizeof(uint64_t));
      struct hk_cs *later = add(cmd, true);
      later->stats.cmds = 1;
      later->sync.dep[HK_SYNC_VDM].cut = r1;

      ndispatched = 0;
      hk_resolve_deferred_oq_available(cmd);
      T("fold-qrange: compute stream with query_access_ranges keeps post standalone",
        nstreams(cmd) == 4 && ndispatched == 1 && dispatched[0].cs == post &&
           dispatched[0].writes == 4 && !qrange->imm_writes.size &&
           !later->imm_writes.size);
   }

   /* 4. Unstamped vkCmdResetEvent2(TOP_OF_PIPE) after a render+barrier marks
    *    query_access so it does not absorb deferred OQ availability, without
    *    withholding NO_QUERY_ACCESS. */
   {
      test_chip = AGX_CHIP_G17P;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct hk_cs *r1 = add(cmd, false);
      struct hk_cs *post = add_post(cmd, r1, 4, false);
      if (!hk_defer_oq_available(cmd, post))
         abort();
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_ALL);

      uint64_t status = 0;
      struct agx_va va = {.addr = 0xb5000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = test_event(&status, &bo, 0, 0);
      hk_CmdResetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&event),
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
      struct hk_cs *reset_cs = last_cs(cmd);
      T("unstamped ResetEvent(TOP_OF_PIPE): keeps NO_QUERY_ACCESS intact",
        reset_cs != post && !reset_cs->query_access_untracked &&
           !reset_cs->query_access_ranges.size);

      ndispatched = 0;
      hk_resolve_deferred_oq_available(cmd);
      T("unstamped ResetEvent(TOP_OF_PIPE): does not absorb deferred OQ post_gfx",
        nstreams(cmd) == 3 && ndispatched == 1 && dispatched[0].cs == post &&
           dispatched[0].writes == 4 && !reset_cs->imm_writes.size);
   }

   test_chip = AGX_CHIP_G17P;
}

static void
test_inline_overflow_extra(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *render = add_inline_render(cmd, 3);
   render->oq_pending_extra = UTIL_DYNARRAY_INIT;
   for (unsigned i = 3; i < 8; ++i) {
      const uint32_t offset = 8 * (i + 1);
      const struct hk_oq_pending extra = {
         .avail_addr = 0x10000 + offset,
         .handle = i + 1,
         .offset_B = offset,
         .avail_size = 8,
      };
      util_dynarray_append(&render->oq_pending_extra, extra);
   }

   hk_resolve_pending_oq_available(cmd);
   struct hk_cs *post = last_cs(cmd);
   T("overflow inline staging allocates one post-graphics stream for all 8",
     cs_allocs == 1 && post != render && post->oq_avail_deferred &&
        post->sync.dep[HK_SYNC_VDM].cut == render &&
        !cmd->state.oq_pending_render && render->oq_pending_count == 0 &&
        render->oq_pending_extra.size == 0);

   const struct libagx_imm_write *writes = post->imm_writes.data;
   const struct hk_oq_stamp *stamps = post->oq_stamps.data;
   bool order_ok =
      util_dynarray_num_elements(&post->imm_writes, struct libagx_imm_write) == 8 &&
      util_dynarray_num_elements(&post->oq_stamps, struct hk_oq_stamp) == 8;
   for (unsigned i = 0; order_ok && i < 8; ++i) {
      const uint32_t offset = 8 * (i + 1);
      order_ok &= writes[i].address == 0x10000 + offset && writes[i].value == 1 &&
                  stamps[i].handle == i + 1 && stamps[i].offset_B == offset &&
                  stamps[i].render_seq == render->sync.seq;
   }
   T("overflow inline staging preserves all 8 availability writes and stamps in order",
     order_ok);

   hk_resolve_deferred_oq_available(cmd);
   T("overflow inline staging dispatches all 8 stores in one post_gfx batch",
     ndispatched == 1 && dispatched[0].cs == post && dispatched[0].writes == 8 &&
        nstreams(cmd) == 2);
   util_dynarray_fini(&render->oq_pending_extra);
}

/* A draw that opens a render stream. */
static struct hk_cs *
draw_stream(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   if (!cs)
      abort();
   cs->type = HK_CS_VDM;
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   cmd->current_cs.gfx = cs;
   cs->stats.cmds = 1;
   return cs;
}

/* Dispatch C1, vkCmdSetEvent(COMPUTE), draw V1, vkCmdWaitEvents(COMPUTE ->
 * dst), draw V2. V2 must wait for C1, which comes before the render pass of
 * the wait, and for earlier submissions, which may have set the event. As a
 * control, the same with the wait between two render passes. */
static void
test_legacy_wait_events_after_dispatch(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G17P, AGX_CHIP_G17G};
   for (unsigned i = 0; i < ARRAY_SIZE(chips) * 4; ++i) {
      const bool in_pass = i & 1, vertex = i & 2;
      test_chip = chips[i / 4];
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.params.features |=
         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;

      struct hk_cs *c1 = add(cmd, true);
      c1->stats.cmds = 1;
      cmd->current_cs.cs = c1;

      uint64_t status = 0;
      struct agx_va va = {.addr = 0xc4000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = test_event(&status, &bo, 0, 0);
      const VkEvent eh = hk_event_to_handle(&event);
      set_event(cmd, &event, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *v1 = draw_stream(cmd);
      T("a draw before the wait does not wait for the dispatch",
        nstreams(cmd) == 2 && !v1->sync.dep[HK_SYNC_CDM].cut);
      if (!in_pass) {
         hk_cmd_buffer_end_graphics_ex(cmd, true);
         hk_sync_end_rendering(cmd, false);
      }

      hk_CmdWaitEvents(hk_cmd_buffer_to_handle(cmd), 1, &eh,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       vertex ? VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
                              : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                       0, NULL, 0, NULL, 0, NULL);
      T("legacy hk_CmdWaitEvents() closes V1 and records no stream",
        !cmd->current_cs.gfx && nstreams(cmd) == 2);

      if (!in_pass)
         hk_sync_begin_rendering(cmd, false);
      struct hk_cs *v2 = draw_stream(cmd);
      const struct hk_sync_dep *cdm = &v2->sync.dep[HK_SYNC_CDM];
      const struct hk_sync_dep *cdm_ta = &v2->sync.dep_ta[HK_SYNC_CDM];

      T(in_pass ? "in-pass hk_CmdWaitEvents() orders V2 after the dispatch"
                : "hk_CmdWaitEvents() orders V2 after the dispatch",
        cdm->cut == c1 && (cdm->prior & HK_SYNC_COMPUTE));
      T("the vertex half waits only if the destination is the vertex stage",
        vertex ? cdm_ta->cut == c1 && (cdm_ta->prior & HK_SYNC_COMPUTE)
               : !cdm_ta->cut && !cdm_ta->prior);
      if (in_pass) {
         T("both halves of V2 follow V1, whose attachments it continues",
           v2->sync.dep[HK_SYNC_VDM].cut == v1 &&
              v2->sync.dep_ta[HK_SYNC_VDM].cut == v1);
      }

      hk_cmd_buffer_end_graphics_ex(cmd, true);
      hk_sync_end_rendering(cmd, false);
   }
   test_chip = AGX_CHIP_G17P;
}

/* Calling vkCmdWaitEvents2() inside an active render pass must close the open
 * VDM stream V1 before updating sync dependencies, so later draws open a
 * resumed VDM stream V2 ordered after the wait rather than recording into V1
 * ahead of it. */
static void
test_wait_events_in_renderpass(void)
{
   test_chip = AGX_CHIP_G17P;

   /* 1. Valid in-pass dependencies on G17P:
    *    mode 0: COLOR_ATTACHMENT_OUTPUT -> FRAGMENT_SHADER
    *    mode 1: FRAGMENT_SHADER -> VERTEX_SHADER
    *    In both, V2 continues V1's attachments, so both halves wait on V1. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->dev.params.features |= DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;

      /* BeginRendering + Draw 1 into V1. */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *v1 = calloc(1, sizeof(*v1));
      if (!v1)
         abort();
      v1->type = HK_CS_VDM;
      list_addtail(&v1->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, v1, &cmd->current_cs.gfx, false);
      cmd->current_cs.gfx = v1;
      v1->stats.cmds = 1;

      uint64_t status = 0;
      struct agx_va va = {.addr = 0xc1000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = test_event(&status, &bo, 0, 0);
      const VkEvent eh = hk_event_to_handle(&event);

      const VkMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = mode == 0
                            ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
                            : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstStageMask = mode == 0
                            ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                            : VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
      };
      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &bar,
      };
      hk_CmdWaitEvents2(hk_cmd_buffer_to_handle(cmd), 1, &eh, &info);

      T("in-pass WaitEvents2 closes V1 and records no stream",
        cmd->sync.in_pass && cmd->current_cs.gfx == NULL &&
           cmd->current_cs.cs == NULL && nstreams(cmd) == 1);

      /* Draw 2 must not reuse V1, whose work precedes the wait. */
      struct hk_cs *v2 = calloc(1, sizeof(*v2));
      if (!v2)
         abort();
      v2->type = HK_CS_VDM;
      list_addtail(&v2->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, v2, &cmd->current_cs.gfx, false);
      cmd->current_cs.gfx = v2;
      v2->stats.cmds = 1;

      T("in-pass WaitEvents2 orders both halves of resumed V2 after V1",
        v2->sync.dep[HK_SYNC_VDM].cut == v1 &&
           v2->sync.dep_ta[HK_SYNC_VDM].cut == v1);

      /* EndRendering closes V2 cleanly. */
      hk_cmd_buffer_end_graphics_ex(cmd, true);
      hk_sync_end_rendering(cmd, false);

      struct hk_queue *q = rzalloc_size(test_context, sizeof(*q));
      q->sync.exact_prior = true;
      struct hk_cmd_buffer *cbs[] = {cmd};
      T("in-pass WaitEvents2 V1 -> V2 resolves cleanly on exact-prior queue",
        hk_sync_resolve_submit(q, cbs, 1, false, false, 0, NULL) &&
           v1->sync.resolved.index != DRM_ASAHI_BARRIER_NONE &&
           v2->sync.resolved.barrier[HK_SYNC_VDM] == v1->sync.resolved.index &&
           v2->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
              v1->sync.resolved.index);
   }

   /* 2. G18G: pre-pass compute C1 -> BeginRendering ->
    *    Draw 1 (V1, independent of C1) -> in-pass WaitEvents2(COMPUTE ->
    *    FRAGMENT) -> Draw 2 (V2). Closing V1 is required so V2 picks up the
    *    CDM dependency on C1 recorded in cmd->sync.req. */
   {
      test_chip = AGX_CHIP_G18G;
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->dev.params.features |= DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;

      struct hk_cs *c1 = add(cmd, true);
      hk_cmd_buffer_end_compute(cmd);

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *v1 = calloc(1, sizeof(*v1));
      if (!v1)
         abort();
      v1->type = HK_CS_VDM;
      list_addtail(&v1->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, v1, &cmd->current_cs.gfx, false);
      cmd->current_cs.gfx = v1;
      v1->stats.cmds = 1;

      uint64_t status = 0;
      struct agx_va va = {.addr = 0xc2000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = test_event(&status, &bo, 0, 0);
      const VkEvent eh = hk_event_to_handle(&event);

      const VkMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      };
      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &bar,
      };
      hk_CmdWaitEvents2(hk_cmd_buffer_to_handle(cmd), 1, &eh, &info);

      T("in-pass WaitEvents2 after compute closes V1 and records no stream",
        cmd->sync.in_pass && cmd->current_cs.gfx == NULL &&
           nstreams(cmd) == 2);

      struct hk_cs *v2 = calloc(1, sizeof(*v2));
      if (!v2)
         abort();
      v2->type = HK_CS_VDM;
      list_addtail(&v2->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, v2, &cmd->current_cs.gfx, false);
      cmd->current_cs.gfx = v2;
      v2->stats.cmds = 1;

      T("in-pass WaitEvents2 orders resumed V2 after C1 and V1",
        v2->sync.dep[HK_SYNC_CDM].cut == c1 &&
           v2->sync.dep[HK_SYNC_VDM].cut == v1);

      hk_cmd_buffer_end_graphics_ex(cmd, true);
      hk_sync_end_rendering(cmd, false);
   }

   /* 3. Legacy out-of-pass hk_CmdWaitEvents() with HOST -> FRAGMENT: the host
    *    set the event before it submitted the wait, so nothing on the GPU has
    *    to wait. */
   {
      test_chip = AGX_CHIP_G17P;
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->dev.params.features |= DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;

      uint64_t status = 0;
      struct agx_va va = {.addr = 0xc3000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = test_event(&status, &bo, 0, 0);
      const VkEvent eh = hk_event_to_handle(&event);

      hk_CmdWaitEvents(hk_cmd_buffer_to_handle(cmd), 1, &eh,
                       VK_PIPELINE_STAGE_HOST_BIT,
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, NULL, 0, NULL,
                       0, NULL);

      T("legacy hk_CmdWaitEvents(HOST->FRAGMENT) records no stream",
        nstreams(cmd) == 0);
   }
}

static void
test_inline_kept_across_pass_merge_barrier(void)
{
   /* A non-stamp pipeline barrier keeps inline OQ availability staged when
    * pass-merge candidacy still owns the same render stream. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *render = add_inline_render(cmd, 1);
      cmd->pass_merge.valid = true;
      cmd->pass_merge.cs = render;

      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, false);
      T("pass-merge barrier keeps inline OQ staged on candidate render",
        cmd->state.oq_pending_render == render && render->oq_pending_count == 1 &&
           cs_allocs == 0);

      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
      T("non-stamp sync_barrier keeps inline OQ staged on candidate render",
        cmd->state.oq_pending_render == render && render->oq_pending_count == 1 &&
           cs_allocs == 0);

      /* A barrier naming HK_SYNC_STAMP in src_kinds must still flush it. */
      hk_sync_barrier(cmd, HK_SYNC_STAMP, HK_SYNC_COMPUTE);
      T("stamp-source sync_barrier flushes inline OQ even with pass_merge.valid",
        cmd->state.oq_pending_render == NULL && render->oq_pending_count == 0 &&
           cs_allocs == 1);
   }

   /* Without a matching pass-merge candidate, pipeline barrier flushes OQ. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *render = add_inline_render(cmd, 1);
      cmd->pass_merge.valid = false;
      cmd->pass_merge.cs = render;

      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, false);
      T("pipeline barrier flushes inline OQ when pass_merge is invalid",
        cmd->state.oq_pending_render == NULL && render->oq_pending_count == 0 &&
           cs_allocs == 1);
   }

   /* Candidate naming a different stream also flushes inline OQ. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *render1 = add_inline_render(cmd, 1);
      struct hk_cs *render2 = add(cmd, false);
      cmd->pass_merge.valid = true;
      cmd->pass_merge.cs = render2;

      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
      T("barrier flushes inline OQ when pass_merge names a different render",
        cmd->state.oq_pending_render == NULL && render1->oq_pending_count == 0 &&
           cs_allocs == 1);
   }
}

static void
test_undo_merge_rendering_restores_sync(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *render = add(cmd, false);
   render->sync.att_exact = true;
   render->sync.att_bloom = 0x1234ull;
   render->sync.usc_inval_elided = true;

   const struct hk_sync_stream saved_sync = render->sync;
   struct hk_cs *saved_last_non_exact = cmd->sync.last_non_exact_gfx_vdm;

   hk_sync_merge_rendering(cmd, render);
   T("merge_rendering marks in_pass and clears att_exact",
     cmd->sync.in_pass && cmd->sync.pass_vdm == render &&
        !render->sync.att_exact &&
        cmd->sync.last_non_exact_gfx_vdm == render);

   /* Simulate usc_inval being restored during merge: undo must not re-mark
    * usc_inval_elided=true after the hardware word was already patched. */
   render->sync.usc_inval_elided = false;
   render->sync.att_bloom |= 0x5678ull;

   hk_sync_undo_merge_rendering(cmd, render, &saved_sync, saved_last_non_exact);
   T("undo_merge_rendering restores sync state and closes in_pass",
     !cmd->sync.in_pass && cmd->sync.pass_vdm == NULL &&
        render->sync.att_exact && render->sync.att_bloom == 0x1234ull &&
        !render->sync.usc_inval_elided &&
        cmd->sync.last_non_exact_gfx_vdm == saved_last_non_exact &&
        cmd->sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_VDM].cut == NULL);
}

/* A dispatch in the open compute stream. */
static struct hk_cmd_buffer *
new_dispatch_cmd(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *cs = add(cmd, true);
   cs->stats.cmds = 1;
   cmd->current_cs.cs = cs;
   return cmd;
}

static void
begin_pass(struct hk_cmd_buffer *cmd, bool in_pass)
{
   if (in_pass) {
      hk_cmd_buffer_end_compute(cmd);
      hk_sync_begin_rendering(cmd, false);
   }
}

static void
end_pass(struct hk_cmd_buffer *cmd, bool in_pass)
{
   if (in_pass) {
      hk_cmd_buffer_end_graphics_ex(cmd, true);
      hk_sync_end_rendering(cmd, false);
   }
}

/* The host flushes asked for since new_cmd(): recorded before an event write,
 * and the kinds left for the end of the submission. */
static void
check_host_flush(const struct hk_cmd_buffer *cmd, bool in_pass,
                 const char *what, unsigned recorded, uint16_t deferred_kinds)
{
   char name[192];
   snprintf(name, sizeof(name), "%s, %s a pass: %s",
            agx_chip_info(test_chip)->name, in_pass ? "in" : "outside", what);
   T(name, memory_flushes == recorded &&
              cmd->sync.host_flush_kinds == deferred_kinds);
}

/* A wait with HOST in its second scope needs one host flush, on the chips that
 * have one (hk_cdm_host_flush_needed()). The set asks for it if it has the
 * same dependency, else the wait. */
static void
test_wait_events_host_flush(void)
{
   static const struct {
      enum agx_chip chip;
      bool flush;
   } chips[] = {
      {AGX_CHIP_G13G, false}, {AGX_CHIP_G14G, false}, {AGX_CHIP_G15S, false},
      {AGX_CHIP_G16G, false}, {AGX_CHIP_G17P, true},  {AGX_CHIP_G17G, true},
      {AGX_CHIP_G17S, true},  {AGX_CHIP_G17C, true},  {AGX_CHIP_G17D, true},
      {AGX_CHIP_G18G, true},
   };
   const VkMemoryBarrier2 compute_only = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   };
   const VkMemoryBarrier2 copy_only = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
   };
   const VkMemoryBarrier2 compute_to_host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkMemoryBarrier2 copy_to_host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkMemoryBarrier2 compute_to_fragment = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkBufferMemoryBarrier2 buffer_to_host = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
      .size = VK_WHOLE_SIZE,
   };
   const VkMemoryRangeBarrierKHR range_to_host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_RANGE_BARRIER_KHR,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkMemoryRangeBarriersInfoKHR ranges = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_RANGE_BARRIERS_INFO_KHR,
      .memoryRangeBarrierCount = 1,
      .pMemoryRangeBarriers = &range_to_host,
   };

#define MEM_DEP(barrier, flags)                                                \
   {                                                                           \
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .dependencyFlags = (flags),  \
      .memoryBarrierCount = 1, .pMemoryBarriers = &(barrier),                  \
   }
   const VkDependencyFlags asymmetric = VK_DEPENDENCY_ASYMMETRIC_EVENT_BIT_KHR;
   const VkDependencyInfo set_compute = MEM_DEP(compute_only, asymmetric);
   const VkDependencyInfo set_copy = MEM_DEP(copy_only, asymmetric);
   const VkDependencyInfo wait_fragment =
      MEM_DEP(compute_to_fragment, asymmetric);
   const VkDependencyInfo wait_copy = MEM_DEP(copy_to_host, asymmetric);
   const VkDependencyInfo both = MEM_DEP(compute_to_host, 0);
#undef MEM_DEP
   const struct {
      const char *name;
      VkDependencyInfo info;
   } asymmetric_waits[] = {
      {"asymmetric wait with a memory barrier asks for the flush",
       {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .dependencyFlags = asymmetric,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &compute_to_host}},
      {"asymmetric wait with a buffer barrier asks for the flush",
       {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .dependencyFlags = asymmetric,
        .bufferMemoryBarrierCount = 1,
        .pBufferMemoryBarriers = &buffer_to_host}},
      {"asymmetric wait with a range barrier asks for the flush",
       {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .pNext = &ranges,
        .dependencyFlags = asymmetric}},
   };

   uint64_t status[2] = {0};
   struct agx_va va = {.addr = 0xc8000};
   struct agx_bo bo = {.va = &va};
   struct hk_event e0 = test_event(&status[0], &bo, 0, 0);
   struct hk_event e1 = test_event(&status[1], &bo, 0, sizeof(uint64_t));
   const VkEvent events[2] = {hk_event_to_handle(&e0), hk_event_to_handle(&e1)};

   for (unsigned c = 0; c < ARRAY_SIZE(chips) * 2; ++c) {
      const bool in_pass = c & 1;
      test_chip = chips[c / 2].chip;
      const unsigned one = chips[c / 2].flush ? 1 : 0;
      const uint16_t compute = one ? HK_SYNC_COMPUTE : 0;
      const uint16_t copy = one ? HK_SYNC_XFER : 0;

      /* vkCmdSetEvent2 and vkCmdWaitEvents2, asymmetric. */
      for (unsigned i = 0; i < ARRAY_SIZE(asymmetric_waits); ++i) {
         struct hk_cmd_buffer *cmd = new_dispatch_cmd();
         VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
         hk_CmdSetEvent2(cb, events[0], &set_compute);
         check_host_flush(cmd, in_pass, "asymmetric set asks for no flush", 0,
                          0);
         begin_pass(cmd, in_pass);
         hk_CmdWaitEvents2(cb, 1, events, &asymmetric_waits[i].info);
         end_pass(cmd, in_pass);
         check_host_flush(cmd, in_pass, asymmetric_waits[i].name, 0, compute);

         /* The host may see the next event before the submission ends. */
         hk_CmdSetEvent2(cb, events[1], &set_compute);
         check_host_flush(cmd, in_pass,
                          "the next event write takes the flush of the wait",
                          one, 0);
      }

      {
         struct hk_cmd_buffer *cmd = new_dispatch_cmd();
         VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
         hk_CmdSetEvent2(cb, events[0], &set_compute);
         begin_pass(cmd, in_pass);
         hk_CmdWaitEvents2(cb, 1, events, &wait_fragment);
         end_pass(cmd, in_pass);
         check_host_flush(cmd, in_pass,
                          "asymmetric wait without HOST asks for no flush", 0,
                          0);
      }

      /* The same dependency in both. */
      {
         struct hk_cmd_buffer *cmd = new_dispatch_cmd();
         VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
         hk_CmdSetEvent2(cb, events[0], &both);
         check_host_flush(cmd, in_pass, "symmetric set records the flush", one,
                          0);
         begin_pass(cmd, in_pass);
         hk_CmdWaitEvents2(cb, 1, events, &both);
         end_pass(cmd, in_pass);
         check_host_flush(cmd, in_pass, "symmetric wait adds no second flush",
                          one, 0);
      }

      /* One wait for a symmetric and an asymmetric event. */
      {
         struct hk_cmd_buffer *cmd = new_dispatch_cmd();
         VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
         const VkDependencyInfo waits[2] = {both, wait_copy};
         hk_CmdSetEvent2(cb, events[0], &both);
         hk_CmdSetEvent2(cb, events[1], &set_copy);
         begin_pass(cmd, in_pass);
         hk_CmdWaitEvents2(cb, 2, events, waits);
         end_pass(cmd, in_pass);
         check_host_flush(cmd, in_pass,
                          "a mixed wait asks only for the asymmetric event",
                          one, copy);
      }

      /* vkCmdSetEvent and vkCmdWaitEvents. Outside a pass, the pipeline
       * barrier of the common code asks for the flush, which
       * vk_common_CmdWaitEvents() above leaves out. */
      const VkMemoryBarrier mem_read = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
      };
      const VkMemoryBarrier mem_host = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      };
      const VkBufferMemoryBarrier buf_host = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
         .size = VK_WHOLE_SIZE,
      };
      const VkImageMemoryBarrier img_host = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      };
      const VkPipelineStageFlags host = VK_PIPELINE_STAGE_HOST_BIT;
      const VkPipelineStageFlags fragment =
         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
      const struct {
         const char *name;
         VkPipelineStageFlags dst;
         const VkMemoryBarrier *mem;
         const VkBufferMemoryBarrier *buf;
         const VkImageMemoryBarrier *img;
         bool host_access;
      } legacy[] = {
         {"vkCmdWaitEvents, memory barrier", host, &mem_host, NULL, NULL, true},
         {"vkCmdWaitEvents, buffer barrier", host, NULL, &buf_host, NULL, true},
         {"vkCmdWaitEvents, image barrier", host, NULL, NULL, &img_host, true},
         {"vkCmdWaitEvents, HOST in one of two barriers", host | fragment,
          &mem_read, &buf_host, NULL, true},
         {"vkCmdWaitEvents without HOST", fragment, &mem_read, NULL, NULL,
          false},
         {"vkCmdWaitEvents, HOST without an access", host, NULL, NULL, NULL,
          false},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(legacy); ++i) {
         struct hk_cmd_buffer *cmd = new_dispatch_cmd();
         VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
         set_event(cmd, &e0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
         begin_pass(cmd, in_pass);
         hk_CmdWaitEvents(cb, 1, events, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          legacy[i].dst, legacy[i].mem ? 1 : 0, legacy[i].mem,
                          legacy[i].buf ? 1 : 0, legacy[i].buf,
                          legacy[i].img ? 1 : 0, legacy[i].img);
         end_pass(cmd, in_pass);
         check_host_flush(cmd, in_pass, legacy[i].name, 0,
                          in_pass && legacy[i].host_access ? compute : 0);
      }
   }
   test_chip = AGX_CHIP_G17P;
}

static void
test_sync_get_cs_for_scope(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S,
                                  AGX_CHIP_G18G};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      test_chip = chips[c];

      /* 1. Event write (event_later pattern): compute 1 -> open compute 2 ->
       *    render 1 (waiting on compute 1 while compute 2 stays open) ->
       *    unstamped SetEvent(ALL). Because render 1 has a higher seq than
       *    open compute 2, hk_event_write() closes compute 2 and opens a new
       *    event stream that must wait on BOTH render 1 AND compute 2. */
      {
         struct hk_cmd_buffer *cmd = new_cmd();
         struct hk_cs *c1 = add(cmd, true);
         c1->stats.cmds = 1;
         struct hk_cs *c2 = add(cmd, true);
         c2->stats.cmds = 1;
         cmd->current_cs.cs = c2;
         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;
         r1->sync.dep[HK_SYNC_CDM].cut = c1;

         uint64_t status = 0;
         struct agx_va va = {.addr = 0xc1000};
         struct agx_bo bo = {.va = &va};
         struct hk_event event = test_event(&status, &bo, 0, 0);
         set_event(cmd, &event, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

         struct hk_cs *ev = cmd->current_cs.cs;
         T("event_write after split open compute waits on render and compute 2",
           ev != NULL && ev != c2 && ev->sync.dep[HK_SYNC_VDM].cut == r1 &&
              ev->sync.dep[HK_SYNC_CDM].cut == c2);
      }

      /* 2. Query command and query reset (query_cs): render 1 was recorded
       *    after open compute 2, so query_cs() closes compute 2 and must wait
       *    on both render 1 and compute 2. */
      for (unsigned reset = 0; reset < 2; ++reset) {
         struct hk_cmd_buffer *cmd = new_cmd();
         struct hk_cs *c1 = add(cmd, true);
         c1->stats.cmds = 1;
         struct hk_cs *c2 = add(cmd, true);
         c2->stats.cmds = 1;
         cmd->current_cs.cs = c2;
         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;

         if (reset) {
            cmd->sync.kind_override = HK_SYNC_QRESET;
            cmd->state.query_reset_recording = true;
         }
         struct hk_cs *q =
            reset ? hk_query_reset_cs(cmd) : hk_query_command_cs(cmd);
         T(reset ? "query_reset_cs after split open compute waits on compute 2"
                 : "query_command_cs after split open compute waits on compute 2",
           q != NULL && q != c2 && q->sync.dep[HK_SYNC_VDM].cut == r1 &&
              q->sync.dep[HK_SYNC_CDM].cut == c2);
      }

      /* 3. Scope HK_SYNC_GFX (hk_flush_render_stores): open compute stream
       *    carrying HK_SYNC_GFX (e.g. FS2CS render) recorded before r1 is
       *    closed and waited on; a contrasting open HK_SYNC_COMPUTE-only
       *    stream recorded before r1 is closed for r1 without adding a
       *    spurious CDM wait. */
      {
         struct hk_cmd_buffer *cmd = new_cmd();
         cmd->sync.kind_override = HK_SYNC_GFX;
         struct hk_cs *c2 = add(cmd, true);
         cmd->sync.kind_override = 0;
         c2->stats.cmds = 1;
         cmd->current_cs.cs = c2;
         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;

         cmd->sync.kind_override = HK_SYNC_ALL;
         struct hk_cs *fl = hk_sync_get_cs_for_scope(cmd, HK_SYNC_GFX);
         cmd->sync.kind_override = 0;
         T("HK_SYNC_GFX scope waits on closed HK_SYNC_GFX compute stream",
           fl != NULL && fl != c2 && fl->sync.dep[HK_SYNC_VDM].cut == r1 &&
              fl->sync.dep[HK_SYNC_CDM].cut == c2);
      }
      {
         struct hk_cmd_buffer *cmd = new_cmd();
         struct hk_cs *c2 = add(cmd, true);
         c2->stats.cmds = 1;
         cmd->current_cs.cs = c2;
         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;

         cmd->sync.kind_override = HK_SYNC_ALL;
         struct hk_cs *fl = hk_sync_get_cs_for_scope(cmd, HK_SYNC_GFX);
         cmd->sync.kind_override = 0;
         T("HK_SYNC_GFX scope adds no spurious wait on non-GFX compute stream",
           fl != NULL && fl != c2 && fl->sync.dep[HK_SYNC_VDM].cut == r1 &&
              fl->sync.dep[HK_SYNC_CDM].cut == NULL);
      }

      /* 4. Contrasting negative controls:
       *    (a) Open compute stream that ALREADY waits on r1 is reused in place
       *        with zero extra split and zero extra waits.
       *    (b) With no open stream (old_cs == NULL), opens exactly one stream
       *        with seq == prev_next_seq + 1. */
      {
         struct hk_cmd_buffer *cmd = new_cmd();
         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;
         struct hk_cs *c2 = add(cmd, true);
         c2->stats.cmds = 1;
         c2->sync.dep[HK_SYNC_VDM].cut = r1;
         cmd->current_cs.cs = c2;
         const unsigned before_streams = nstreams(cmd);
         const uint32_t before_seq = cmd->sync.next_seq;

         struct hk_cs *reused = hk_sync_get_cs_for_scope(cmd, HK_SYNC_ALL);
         T("open compute already meeting scope is reused with zero split",
           reused == c2 && nstreams(cmd) == before_streams &&
              cmd->sync.next_seq == before_seq &&
              reused->sync.dep[HK_SYNC_VDM].cut == r1 &&
              reused->sync.dep[HK_SYNC_CDM].cut == NULL);
      }
      {
         struct hk_cmd_buffer *cmd = new_cmd();
         struct hk_cs *c1 = add(cmd, true);
         c1->stats.cmds = 1;
         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;
         const uint32_t before_seq = cmd->sync.next_seq;

         struct hk_cs *fresh = hk_sync_get_cs_for_scope(cmd, HK_SYNC_ALL);
         T("no open stream creates single stream waiting on prior prefix",
           fresh != NULL && fresh->sync.seq == before_seq + 1 &&
              fresh->sync.dep[HK_SYNC_VDM].cut == r1 &&
              fresh->sync.dep[HK_SYNC_CDM].cut == c1);
      }
   }

   /* 5. old_cs == NULL with a pending lead timestamp carrier flushed inside
    *    hk_cmd_buffer_get_cs(): cs->sync.seq advances past prev_next_seq + 1,
    *    so hk_sync_get_cs_for_scope(HK_SYNC_STAMP) waits on the carrier. */
   {
      test_chip = AGX_CHIP_G17S;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                              ts_query(0));
      const uint32_t before_seq = cmd->sync.next_seq;
      struct hk_cs *cs = hk_sync_get_cs_for_scope(cmd, HK_SYNC_STAMP);
      struct hk_cs *carrier =
         list_first_entry(&cmd->control_streams, struct hk_cs, node);
      T("old_cs == NULL waits on lead-timestamp carrier flushed during get_cs",
        cs != NULL && carrier != cs && cs->sync.seq > before_seq + 1 &&
           cs->sync.dep[HK_SYNC_CDM].cut == carrier);
   }

   /* 6. hk_event_write() with imm_writes draining and sealing the stream on
    *    G18G rotates off the sealed stream onto a fresh stream that waits on
    *    it. */
   {
      test_chip = AGX_CHIP_G18G;
      struct hk_cmd_buffer *cmd = new_cmd();
      cmd->sync.kind_override = HK_SYNC_XFER;
      struct hk_cs *c1 = add(cmd, true);
      cmd->sync.kind_override = 0;
      util_dynarray_init(&c1->imm_writes, test_context);
      struct libagx_imm_write w = {.address = 0xd0000, .value = 1};
      util_dynarray_append(&c1->imm_writes, w);
      cmd->current_cs.cs = c1;
      cmd->state.imm_write_recording = true;

      uint64_t status = 0;
      struct agx_va va = {.addr = 0xd1000};
      struct agx_bo bo = {.va = &va};
      struct hk_event event = test_event(&status, &bo, 0, 0);
      seal_on_dispatch_imm = true;
      set_event(cmd, &event, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
      cmd->state.imm_write_recording = false;

      struct hk_cs *ev = cmd->current_cs.cs;
      T("event_write rotates off G18G stream sealed by hk_dispatch_imm_writes",
        ndispatched == 1 && c1->g18_dispatch_sealed && ev != NULL &&
           ev != c1 && !ev->g18_dispatch_sealed &&
           ev->sync.dep[HK_SYNC_CDM].cut == c1);
   }
   test_chip = AGX_CHIP_G17P;
}

static void
test_range_barrier_lowering_and_oom(void)
{
   /* 1. Absent pNext, unrelated pNext, and empty range-barrier list return
    *    VK_SUCCESS with *barriers_out == NULL (fast path, no allocation). */
   {
      VkDependencyInfo in = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      VkDependencyInfo out = {0};
      VkBufferMemoryBarrier2 *b = (VkBufferMemoryBarrier2 *)(uintptr_t)0x1234;
      T("range barriers absent (pNext == NULL)",
        hk_lower_range_barriers(&in, &out, &b) == VK_SUCCESS && b == NULL);

      VkBaseInStructure unrelated = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO};
      in.pNext = &unrelated;
      b = (VkBufferMemoryBarrier2 *)(uintptr_t)0x1234;
      T("range barriers absent (unrelated pNext)",
        hk_lower_range_barriers(&in, &out, &b) == VK_SUCCESS && b == NULL);

      VkMemoryRangeBarriersInfoKHR empty_ranges = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_RANGE_BARRIERS_INFO_KHR,
         .memoryRangeBarrierCount = 0,
      };
      in.pNext = &empty_ranges;
      b = (VkBufferMemoryBarrier2 *)(uintptr_t)0x1234;
      T("range barriers absent (count == 0)",
        hk_lower_range_barriers(&in, &out, &b) == VK_SUCCESS && b == NULL);
   }

   /* 2. Valid range barrier folds with existing buffer barriers. */
   {
      VkBufferMemoryBarrier2 existing = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .size = VK_WHOLE_SIZE,
      };
      VkMemoryRangeBarrierKHR range = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_RANGE_BARRIER_KHR,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
         .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
         .srcQueueFamilyIndex = 1,
         .dstQueueFamilyIndex = 2,
      };
      VkMemoryRangeBarriersInfoKHR ranges = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_RANGE_BARRIERS_INFO_KHR,
         .memoryRangeBarrierCount = 1,
         .pMemoryRangeBarriers = &range,
      };
      VkDependencyInfo in = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .pNext = &ranges,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &existing,
      };
      VkDependencyInfo out = {0};
      VkBufferMemoryBarrier2 *b = NULL;
      VkResult res = hk_lower_range_barriers(&in, &out, &b);
      T("range barriers fold with existing buffer barrier",
        res == VK_SUCCESS && b != NULL && out.pNext == NULL &&
           out.bufferMemoryBarrierCount == 2 &&
           out.pBufferMemoryBarriers == b &&
           b[0].srcStageMask == existing.srcStageMask &&
           b[1].srcStageMask == range.srcStageMask &&
           b[1].dstAccessMask == range.dstAccessMask &&
           b[1].srcQueueFamilyIndex == 1 && b[1].dstQueueFamilyIndex == 2 &&
           b[1].buffer == VK_NULL_HANDLE && b[1].size == VK_WHOLE_SIZE);
      free(b);
   }

   /* 3. Overflowing combined count reports VK_ERROR_OUT_OF_HOST_MEMORY and
    *    records the error on cmd in both hk_CmdSetEvent2 and hk_CmdWaitEvents2
    *    without silently dropping the range barriers. */
   {
      VkMemoryRangeBarrierKHR range = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_RANGE_BARRIER_KHR,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      VkMemoryRangeBarriersInfoKHR ranges = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_RANGE_BARRIERS_INFO_KHR,
         .memoryRangeBarrierCount = 1,
         .pMemoryRangeBarriers = &range,
      };
      VkDependencyInfo overflow_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .pNext = &ranges,
         .bufferMemoryBarrierCount = UINT32_MAX,
      };
      VkDependencyInfo out = {0};
      VkBufferMemoryBarrier2 *b = (VkBufferMemoryBarrier2 *)(uintptr_t)0x1234;
      T("range barrier count overflow returns VK_ERROR_OUT_OF_HOST_MEMORY",
        hk_lower_range_barriers(&overflow_dep, &out, &b) ==
           VK_ERROR_OUT_OF_HOST_MEMORY && b == NULL);

      uint64_t status[2] = {0};
      struct agx_va va = {.addr = 0xd2000};
      struct agx_bo bo = {.va = &va};
      struct hk_event e0 = test_event(&status[0], &bo, 0, 0);
      struct hk_event e1 = test_event(&status[1], &bo, 8, 0);

      struct hk_cmd_buffer *cmd = new_cmd();
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&e0),
                      &overflow_dep);
      T("hk_CmdSetEvent2 records OOM on range barrier failure",
        vk_command_buffer_get_record_result(&cmd->vk) ==
           VK_ERROR_OUT_OF_HOST_MEMORY && !cmd->state.uses_events);

      /* Multi-event wait where event 0 lowers cleanly and event 1 fails:
       * event 0's lowered allocation must be freed and OOM recorded. */
      cmd = new_cmd();
      VkEvent evs[2] = {hk_event_to_handle(&e0), hk_event_to_handle(&e1)};
      VkDependencyInfo deps[2] = {
         {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .pNext = &ranges},
         overflow_dep,
      };
      hk_CmdWaitEvents2(hk_cmd_buffer_to_handle(cmd), 2, evs, deps);
      T("hk_CmdWaitEvents2 records OOM on range barrier failure",
        vk_command_buffer_get_record_result(&cmd->vk) ==
           VK_ERROR_OUT_OF_HOST_MEMORY && !cmd->state.uses_events);
   }
}

int
main(void)
{
   test_context = ralloc_context(NULL);
   test_inline_stamps();
   test_inline_overflow_extra();
   test_inline_fallback(true);
   test_inline_fallback(false);
   test_inline_copy();
   test_inline_transition();
   test_inline_event(false);
   test_inline_event(true);
   test_inline_pending_timestamp();
   test_defer();
   test_stamped();
   test_keep();
   test_movable();
   test_order();
   test_order_forward();
   test_stamp_chips();
   test_join_moves_query_access_ranges();
   test_no_query_access_and_m5_reverse();
   test_retired_render_stamps_inline();
   test_oq_post_gfx_stamp_kind();
   test_oq_post_gfx_heap_promotion();
   test_event_retirement_stamping();
   test_event_stamp_not_copied();
   test_event_after_render_query();
   test_event_carrier_keeps_prior_submission();
   test_oq_narrow_sync_and_compute_fold();
   test_event_stream_rotation_tracking();
   test_oq_query_range_and_event_guards();
   test_wait_events_in_renderpass();
   test_legacy_wait_events_after_dispatch();
   test_inline_kept_across_pass_merge_barrier();
   test_undo_merge_rendering_restores_sync();
   test_wait_events_host_flush();
   test_sync_get_cs_for_scope();
   test_range_barrier_lowering_and_oom();
   ralloc_free(test_context);
   printf("%u tests, %u failures\n", tests, failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
