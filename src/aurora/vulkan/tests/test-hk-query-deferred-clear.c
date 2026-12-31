/* SPDX-License-Identifier: MIT */

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "hk_render_pack.h"

#undef NDEBUG
#include <assert.h>

/* Record the clear's launch on a CPU-backed stream. The driver still drops
 * the retained render, recycles it, selects the fill program and ends the
 * compute stream before acquiring the query stream. A launch that copies
 * pending timestamps is recorded too.
 */
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier, enum libagx_program idx,
                                void *data, size_t data_size);

struct hk_cs *__real_hk_clear_deferred_batch_with_render(
   struct hk_cmd_buffer *cmd,
   const struct hk_deferred_clear *const *color_entries, unsigned color_count,
   const struct hk_deferred_clear *depth_entry,
   const struct hk_deferred_clear *stencil_entry, uint32_t width,
   uint32_t height, bool from_gfx);
struct hk_cs *__wrap_hk_clear_deferred_batch_with_render(
   struct hk_cmd_buffer *cmd,
   const struct hk_deferred_clear *const *color_entries, unsigned color_count,
   const struct hk_deferred_clear *depth_entry,
   const struct hk_deferred_clear *stencil_entry, uint32_t width,
   uint32_t height, bool from_gfx);

static struct hk_cs *last_fill_cs;
static unsigned fill_count, fast_clear_count;

struct mock_coalesce_batch_rec {
   unsigned color_count;
   const struct hk_image *color_imgs[HK_MAX_RTS];
   VkFormat color_fmts[HK_MAX_RTS];
   const struct hk_image *depth_img;
   const struct hk_image *stencil_img;
   uint32_t width, height;
   bool from_gfx;
   struct hk_cs *cs;
};
static bool mock_coalesce_render;
static int mock_coalesce_fail_at = -1;
static unsigned mock_coalesce_count;
static struct mock_coalesce_batch_rec mock_coalesce_recs[HK_MAX_DEFERRED_CLEARS];

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   if (idx == LIBAGX_COPY_TIMESTAMPS) {
      assert(!cmd->state.query_reset_recording);
      struct hk_cs *copy_cs = hk_cmd_buffer_get_cs(cmd, true);
      assert(copy_cs && (copy_cs->sync.kind & HK_SYNC_STAMP));
      copy_cs->stats.cmds++;
      return;
   }
   if (idx == LIBAGX_FILL_UINT4) {
      fill_count++;
   } else {
      assert(data_size == sizeof(struct libagx_fast_clear_args));
      assert(idx >= LIBAGX_FAST_CLEAR(0, 0) && idx <= LIBAGX_FAST_CLEAR(4, 2));
      fast_clear_count++;
   }
   assert(!cmd->state.query_reset_recording);
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
   assert(cs);
   assert(!(cs->sync.kind & HK_SYNC_STAMP));
   cs->stats.cmds++;
   last_fill_cs = cs;
}

static struct hk_cs *
record_render(struct hk_cmd_buffer *cmd)
{
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *cs = hk_cs_create(cmd, false);
   assert(cs);
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   cs->cr.process_empty_tiles = true;
   cs->current = hk_cmd_buffer_emit_vdm_terminate(cmd, cs->current);
   hk_sync_end_rendering(cmd, false);
   return cs;
}

struct hk_cs *
__wrap_hk_clear_deferred_batch_with_render(
   struct hk_cmd_buffer *cmd,
   const struct hk_deferred_clear *const *color_entries, unsigned color_count,
   const struct hk_deferred_clear *depth_entry,
   const struct hk_deferred_clear *stencil_entry, uint32_t width,
   uint32_t height, bool from_gfx)
{
   if (!mock_coalesce_render) {
      return __real_hk_clear_deferred_batch_with_render(
         cmd, color_entries, color_count, depth_entry, stencil_entry, width,
         height, from_gfx);
   }

   if (mock_coalesce_fail_at >= 0 &&
       (int)mock_coalesce_count == mock_coalesce_fail_at)
      return NULL;

   if (!from_gfx)
      hk_sync_xfer_begin(cmd);
   struct hk_cs *cs = record_render(cmd);
   if (cmd->sync_pass_records.size > 0) {
      struct hk_sync_pass_record rec = {
         .first = cs,
         .last = cs,
      };
      util_dynarray_append(&cmd->sync_pass_records, rec);
   }
   if (!from_gfx)
      hk_sync_xfer_end(cmd);

   assert(mock_coalesce_count < ARRAY_SIZE(mock_coalesce_recs));
   struct mock_coalesce_batch_rec *r = &mock_coalesce_recs[mock_coalesce_count++];
   *r = (struct mock_coalesce_batch_rec){
      .color_count = color_count,
      .depth_img = depth_entry ? depth_entry->image : NULL,
      .stencil_img = stencil_entry ? stencil_entry->image : NULL,
      .width = width,
      .height = height,
      .from_gfx = from_gfx,
      .cs = cs,
   };
   for (unsigned i = 0; i < color_count; ++i) {
      r->color_imgs[i] = color_entries[i]->image;
      r->color_fmts[i] = color_entries[i]->format != VK_FORMAT_UNDEFINED
                            ? color_entries[i]->format
                            : color_entries[i]->image->vk.format;
   }
   return cs;
}

static void
test_query_after_clear(bool preceding_render, bool reset)
{
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                             DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   uint8_t roots[2 * HK_G17P_VDM_ROOT_SIZE + 3 * HK_M5_CDM_ROOT_SIZE];
   cmd.uploader.streams.map = roots;
   cmd.uploader.streams.capacity = sizeof(roots);

   struct hk_cs *render = preceding_render ? record_render(&cmd) : NULL;
   struct hk_cs *retained = record_render(&cmd);

   /* Two single-sample color attachments share the clear-only render. Each
    * becomes a compute fill, so the final CDM and VDM indices differ even
    * when there is a preceding render.
    */
   struct hk_device_memory local_mem = {0};
   struct hk_image images[2] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      struct hk_image *img = &images[i];
      img->vk.image_type = VK_IMAGE_TYPE_2D;
      img->vk.extent = (VkExtent3D){4, 4, 1};
      img->vk.array_layers = img->vk.mip_levels = 1;
      img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img->plane_count = 1;
      img->planes[0].mem = &local_mem;
      img->planes[0].addr = 0x10000000ULL + (uint64_t)i * 0x10000ULL;
      img->planes[0].layout = (struct ail_layout){
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .tiling = AIL_TILING_TWIDDLED,
         .sample_count_sa = 1,
         .layer_stride_B = 64,
         .size_B = 64,
         .level_offsets_B = {0, 64},
      };
      cmd.state.deferred_clear[cmd.state.deferred_clear_count++] =
         (struct hk_deferred_clear){.image = img,
                                    .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
                                    .from_gfx = true,
                                    .vdm_cs = retained};
   }

   if (reset) {
      cmd.sync.kind_override = HK_SYNC_QRESET;
      cmd.state.query_reset_recording = true;
   }
   struct hk_cs *query =
      reset ? hk_query_reset_cs(&cmd) : hk_query_command_cs(&cmd);
   assert(query && !vk_command_buffer_has_error(&cmd.vk));
   assert(cmd.state.deferred_clear_count == 0);
   if (reset) {
      assert(cmd.state.query_reset_recording);
      assert(query->sync.kind == HK_SYNC_QRESET);
   }
   query->stats.cmds++;
   struct hk_queue queue = {0};
   queue.sync.exact_prior = true;
   struct hk_cmd_buffer *cmds[] = {&cmd};
   assert(hk_sync_resolve_submit(&queue, cmds, 1, false, false, 0, NULL));

   const unsigned expected_clear_cdms = 1u;
   assert(queue.sync.submitted[HK_SYNC_VDM] == (unsigned)preceding_render);
   assert(queue.sync.submitted[HK_SYNC_CDM] == expected_clear_cdms + 1);
   assert(query->sync.resolved.barrier[HK_SYNC_VDM] ==
          (render ? render->sync.resolved.index : DRM_ASAHI_BARRIER_NONE));
   assert(query->sync.dep[HK_SYNC_VDM].cut == render);
   assert(query->sync.resolved.barrier[HK_SYNC_CDM] == expected_clear_cdms);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   assert(list_is_empty(&pool.free_cs));
   util_dynarray_fini(&cmd.sync_pass_records);
}

/* The fill of a clear-only render pass is recorded after the barriers that
 * followed the pass. Later work waits for it, but the vertex half of a render
 * only if one of these barriers made the image visible outside of attachments,
 * if the image may share its memory, or if the flush happens mid-pass. */
static void
test_vertex_wait_after_clear(bool visible, bool shares_memory, bool in_pass)
{
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                             DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   uint8_t roots[2 * HK_G17P_VDM_ROOT_SIZE + 3 * HK_M5_CDM_ROOT_SIZE];
   cmd.uploader.streams.map = roots;
   cmd.uploader.streams.capacity = sizeof(roots);

   struct hk_cs *retained = in_pass ? NULL : record_render(&cmd);
   cmd.sync.in_pass = in_pass;

   struct hk_device_memory local_mem = {0};
   struct hk_image img = {0};
   img.vk.image_type = VK_IMAGE_TYPE_2D;
   img.vk.extent = (VkExtent3D){4, 4, 1};
   img.vk.array_layers = img.vk.mip_levels = 1;
   img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img.plane_count = 1;
   img.has_va_alias = shares_memory;
   img.planes[0].mem = &local_mem;
   img.planes[0].addr = 0x10000000ULL;
   img.planes[0].layout = (struct ail_layout){
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .sample_count_sa = 1,
      .layer_stride_B = 64,
      .size_B = 64,
      .level_offsets_B = {0, 64},
   };
   cmd.state.deferred_clear[cmd.state.deferred_clear_count++] =
      (struct hk_deferred_clear){.image = &img,
                                 .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
                                 .from_gfx = true,
                                 .non_att_visible = visible,
                                 .vdm_cs = retained};

   last_fill_cs = NULL;
   hk_flush_deferred_clears(&cmd);
   assert(cmd.state.deferred_clear_count == 0 && last_fill_cs);

#define CDM_CUT(kind) cmd.sync.req[util_logbase2(kind)][HK_SYNC_CDM].cut
   assert(CDM_CUT(HK_SYNC_GFX_FRAG) == last_fill_cs);
   assert(CDM_CUT(HK_SYNC_COMPUTE) == last_fill_cs);
   assert(CDM_CUT(HK_SYNC_XFER) == last_fill_cs);
   struct hk_cs *vertex =
      visible || shares_memory || in_pass ? last_fill_cs : NULL;
   assert(CDM_CUT(HK_SYNC_GFX) == vertex);
   assert(CDM_CUT(HK_SYNC_GFX_IMG) == vertex);
#undef CDM_CUT

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
}

static void
test_pending_timestamp_before_query_reset(bool stamp_copy)
{
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                             DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   uint8_t roots[2 * HK_G17P_VDM_ROOT_SIZE + 5 * HK_M5_CDM_ROOT_SIZE];
   cmd.uploader.streams.map = roots;
   cmd.uploader.streams.capacity = sizeof(roots);

   struct agx_timestamp_req req = {
      .addr = 0x1000,
      .handle = 1,
      .offset_B = 0,
   };
   if (stamp_copy) {
      hk_sync_write_timestamp(&cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, req);
      struct agx_timestamp_req req2 = {
         .addr = 0x1008,
         .handle = 1,
         .offset_B = 8,
      };
      hk_sync_write_timestamp(&cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, req2);
      assert(cmd.sync.lead_ts.handle == req.handle);
      assert(cmd.sync.stamp_copy_count == 1);
   } else {
      hk_sync_write_timestamp(&cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, req);
   }

   struct hk_image img = {0};
   img.vk.image_type = VK_IMAGE_TYPE_2D;
   img.vk.extent = (VkExtent3D){4, 4, 1};
   img.vk.array_layers = img.vk.mip_levels = 1;
   img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img.plane_count = 1;
   img.planes[0].layout = (struct ail_layout){
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .sample_count_sa = 1,
      .layer_stride_B = 64,
      .level_offsets_B = {0, 64},
   };
   cmd.state.deferred_clear[cmd.state.deferred_clear_count++] =
      (struct hk_deferred_clear){.image = &img,
                                 .aspects = VK_IMAGE_ASPECT_COLOR_BIT};

   last_fill_cs = NULL;
   cmd.sync.kind_override = HK_SYNC_QRESET;
   cmd.state.query_reset_recording = true;
   struct hk_cs *query = hk_query_reset_cs(&cmd);
   assert(query && !vk_command_buffer_has_error(&cmd.vk));
   assert(cmd.state.deferred_clear_count == 0);
   assert(cmd.state.query_reset_recording);
   assert(query->sync.kind == HK_SYNC_QRESET);
   assert(last_fill_cs && (last_fill_cs->sync.kind & HK_SYNC_XFER) &&
          !(last_fill_cs->sync.kind & (HK_SYNC_STAMP | HK_SYNC_QRESET)));
   query->stats.cmds++;
   cmd.sync.kind_override = 0;
   cmd.state.query_reset_recording = false;

   hk_sync_barrier(&cmd, HK_SYNC_XFER, HK_SYNC_GFX);
   struct hk_cs *render = record_render(&cmd);

   struct hk_queue queue = {0};
   queue.sync.exact_prior = true;
   struct hk_cmd_buffer *cmds[] = {&cmd};
   assert(hk_sync_resolve_submit(&queue, cmds, 1, false, false, 0, NULL));

   assert(render->sync.resolved.barrier[HK_SYNC_CDM] ==
          last_fill_cs->sync.resolved.index);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   assert(list_is_empty(&pool.free_cs));
   util_dynarray_fini(&cmd.sync_pass_records);
}

/* A barrier after an occlusion query pass writes the query availability in a
 * stream that only query commands wait for. A deferred clear must not be
 * filled there: the next render pass would not wait for the fill. */
static void
test_oq_pending_after_clear(void)
{
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                             DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   uint8_t roots[2 * HK_G17P_VDM_ROOT_SIZE + 5 * HK_M5_CDM_ROOT_SIZE];
   cmd.uploader.streams.map = roots;
   cmd.uploader.streams.capacity = sizeof(roots);

   struct hk_cs *query_render = record_render(&cmd);
   query_render->oq_pending[0] = (struct hk_oq_pending){
      .avail_addr = 0x1000,
      .handle = 1,
      .avail_size = 4,
   };
   query_render->oq_pending_count = 1;
   cmd.state.oq_pending_render = query_render;

   struct hk_image img = {0};
   img.vk.image_type = VK_IMAGE_TYPE_2D;
   img.vk.extent = (VkExtent3D){4, 4, 1};
   img.vk.array_layers = img.vk.mip_levels = 1;
   img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img.plane_count = 1;
   img.planes[0].layout = (struct ail_layout){
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .sample_count_sa = 1,
      .layer_stride_B = 64,
      .level_offsets_B = {0, 64},
   };
   cmd.state.deferred_clear[cmd.state.deferred_clear_count++] =
      (struct hk_deferred_clear){.image = &img,
                                 .aspects = VK_IMAGE_ASPECT_COLOR_BIT};

   const VkMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &bar,
   };
   last_fill_cs = NULL;
   hk_sync_pipeline_barrier_info(&cmd, &info, false);
   assert(!vk_command_buffer_has_error(&cmd.vk));
   assert(!cmd.state.oq_pending_render);
   assert(!last_fill_cs && cmd.state.deferred_clear_count == 1);
   assert(!cmd.state.deferred_clear_hold);

   hk_flush_deferred_clears(&cmd);
   assert(cmd.state.deferred_clear_count == 0);
   assert(last_fill_cs && (last_fill_cs->sync.kind & HK_SYNC_XFER));
   struct hk_cs *render = record_render(&cmd);
   assert(render->sync.dep[HK_SYNC_CDM].cut == last_fill_cs);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   assert(list_is_empty(&pool.free_cs));
   util_dynarray_fini(&cmd.sync_pass_records);
}

static void
test_g18g_deferred_clear_and_empty_render(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G18G;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   uint8_t roots[2 * HK_G17P_VDM_ROOT_SIZE + 2 * HK_M5_CDM_ROOT_SIZE];
   cmd.uploader.main.map = roots;
   cmd.uploader.main.capacity = sizeof(roots);
   cmd.uploader.streams.map = roots;
   cmd.uploader.streams.capacity = sizeof(roots);

   struct hk_image color_img = {0};
   color_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   color_img.vk.image_type = VK_IMAGE_TYPE_2D;
   color_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   color_img.vk.extent = (VkExtent3D){64, 64, 1};
   color_img.vk.array_layers = color_img.vk.mip_levels = 1;
   color_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   color_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   color_img.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   color_img.plane_count = 1;
   color_img.planes[0].layout = (struct ail_layout){
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .sample_count_sa = 1,
      .layer_stride_B = 64 * 64 * 4,
      .level_offsets_B = {0, 64 * 64 * 4},
   };

   struct hk_image_view color_view = {0};
   color_view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   color_view.vk.image = &color_img.vk;
   color_view.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   color_view.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   color_view.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   color_view.vk.base_mip_level = 0;
   color_view.vk.level_count = 1;
   color_view.vk.base_array_layer = 0;
   color_view.vk.layer_count = 1;

   const VkImageSubresourceRange color_range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   const VkClearValue color_val = {
      .color = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}},
   };

   /* 1. AGX2 (G13G) stays off; M5 (G17G/G17S) and G18G defer whole-image clears. */
   dev.dev.chip = AGX_CHIP_G13G;
   assert(!hk_defer_clear(&cmd, &color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                          &color_val, 1, &color_range));
   assert(cmd.state.deferred_clear_count == 0);

   static const enum agx_chip m5_chips[] = { AGX_CHIP_G17G, AGX_CHIP_G17S };
   for (unsigned i = 0; i < ARRAY_SIZE(m5_chips); ++i) {
      dev.dev.chip = m5_chips[i];
      assert(hk_defer_clear(&cmd, &color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                            &color_val, 1, &color_range));
      assert(cmd.state.deferred_clear_count == 1);
      cmd.state.deferred_clear_count = 0;
   }

   dev.dev.chip = AGX_CHIP_G18G;
   assert(hk_defer_clear(&cmd, &color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                         &color_val, 1, &color_range));
   assert(cmd.state.deferred_clear_count == 1);

   /* 2. Next rendering pass in COLOR_ATTACHMENT_OPTIMAL absorbs it into
    * LOAD_OP_CLEAR and consumes the deferred entry. */
   VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&color_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   VkRenderingInfo copy;
   VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
   const VkRenderingInfo *taken = hk_take_deferred_clears(
      &cmd, &info, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pColorAttachments[0].clearValue.color.float32[0] == 0.25f);
   assert(taken->pColorAttachments[0].clearValue.color.float32[2] == 0.75f);
   assert(cmd.state.deferred_clear_count == 0);

   /* 3. Empty clear-only VDM render pass on G18G defers with keep_vdm=true,
    * then drops the retained VDM stream when the next render absorbs it. */
   struct hk_cs *empty_cs = record_render(&cmd);
   empty_cs->g17p_pass_ends = true;
   empty_cs->cr.width = 64;
   empty_cs->cr.height = 64;
   empty_cs->tib.nr_samples = 1;
   cmd.current_cs.gfx = empty_cs;
   cmd.sync.pass_vdm = empty_cs;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {64, 64}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &color_view,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   memcpy(cmd.state.gfx.render.color_att[0].clear_colour,
          color_val.color.uint32, sizeof(color_val.color.uint32));

   /* Returns false because keep_vdm keeps the finalized VDM stream alive. */
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == empty_cs);
   assert(!list_is_empty(&cmd.control_streams));

   /* Absorbing the deferred clear drops and recycles empty_cs. */
   taken = hk_take_deferred_clears(&cmd, &info, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* 4. M5 (G17G) empty clear-only VDM render pass remains eligible as well. */
   dev.dev.chip = AGX_CHIP_G17G;
   struct hk_cs *m5_cs = record_render(&cmd);
   m5_cs->g17p_pass_ends = true;
   m5_cs->cr.width = 64;
   m5_cs->cr.height = 64;
   m5_cs->tib.nr_samples = 1;
   cmd.current_cs.gfx = m5_cs;
   cmd.sync.pass_vdm = m5_cs;
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == m5_cs);
   taken = hk_take_deferred_clears(&cmd, &info, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static struct hk_image
make_clear_test_image(struct hk_device_memory *mem, uint64_t addr,
                      uint64_t size_B, uint32_t width, uint32_t height,
                      VkFormat format, VkImageAspectFlags aspects,
                      VkImageUsageFlags usage, VkImageCreateFlags flags,
                      uint32_t mip_levels, uint32_t array_layers)
{
   struct hk_image img = {0};
   img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img.vk.image_type = VK_IMAGE_TYPE_2D;
   img.vk.format = format;
   img.vk.extent = (VkExtent3D){width, height, 1};
   img.vk.mip_levels = mip_levels;
   img.vk.array_layers = array_layers;
   img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img.vk.aspects = aspects;
   img.vk.usage = usage;
   img.vk.create_flags = flags;
   img.plane_count =
      (aspects == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ? 2
                                                                             : 1;
   for (unsigned p = 0; p < img.plane_count; ++p) {
      img.planes[p].mem = mem;
      img.planes[p].addr = addr ? addr + (uint64_t)p * size_B : 0;
      img.planes[p].layout = (struct ail_layout){
         .format = p == 1 ? PIPE_FORMAT_S8_UINT
                          : (aspects & VK_IMAGE_ASPECT_DEPTH_BIT
                                ? PIPE_FORMAT_Z32_FLOAT
                                : PIPE_FORMAT_R16G16B16A16_FLOAT),
         .tiling = AIL_TILING_TWIDDLED,
         .sample_count_sa = 1,
         .size_B = size_B,
         .layer_stride_B = size_B / MAX2(array_layers, 1),
         .level_offsets_B = {0, size_B},
      };
   }
   return img;
}

static struct hk_image_view
make_clear_test_view(struct hk_image *img, VkImageViewType view_type,
                     VkFormat format, VkImageAspectFlags aspects,
                     uint32_t base_mip, uint32_t base_layer)
{
   struct hk_image_view view = {0};
   view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view.vk.image = &img->vk;
   view.vk.view_type = view_type;
   view.vk.format = format;
   view.vk.aspects = aspects;
   view.vk.base_mip_level = base_mip;
   view.vk.level_count = 1;
   view.vk.base_array_layer = base_layer;
   view.vk.layer_count = 1;
   return view;
}

static void
test_rphead_large_undef_alias_batch(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);
   cmd.render_pack.head_open = true;

   struct hk_device_memory local_mem = {0};
   struct hk_image att_img = make_clear_test_image(
      &local_mem, 0x1000000, 0x100000, 3216, 2080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);

   struct hk_render_pack_pass pass = {0};
   pass.color_count = 1;
   pass.att[0].image = &att_img.vk;

   /* 75 distinct non-overlapping ALIAS_BIT UNDEFINED transitions in one barrier
    * (mimicking vkd3d-proton UE5 RDG batches > HK_RENDER_PACK_TRANSITIONS=32). */
   struct hk_image batch[75];
   VkImageMemoryBarrier2 barriers[75];
   for (unsigned i = 0; i < ARRAY_SIZE(batch); ++i) {
      batch[i] = make_clear_test_image(
         &local_mem, 0x2000000 + (uint64_t)i * 0x40000, 0x20000, 256, 256,
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
      barriers[i] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&batch[i]),
      };
   }
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = ARRAY_SIZE(barriers),
      .pImageMemoryBarriers = barriers,
   };
   hk_render_pack_note_barrier(&cmd, &dep);

   /* Must NOT falsely overflow into head_undef_alias_overflow. */
   assert(cmd.render_pack.transitions_overflow);
   assert(!cmd.render_pack.head_undef_alias_overflow);
   assert(cmd.render_pack.head_dep != HK_M5_MERGE_DEP_END);
   assert(!hk_render_pack_pass_aliases_va_ranges(
      &pass, &cmd.render_pack_undef_alias_va,
      cmd.render_pack.head_undef_alias_overflow));

   /* A 76th overlapping ALIAS_BIT UNDEFINED barrier MUST strictly refuse. */
   struct hk_image overlap_img = make_clear_test_image(
      &local_mem, 0x1080000, 0x40000, 256, 256, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   VkImageMemoryBarrier2 overlap_b = barriers[0];
   overlap_b.image = hk_image_to_handle(&overlap_img);
   const VkDependencyInfo overlap_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &overlap_b,
   };
   hk_render_pack_note_barrier(&cmd, &overlap_dep);
   assert(!cmd.render_pack.head_undef_alias_overflow);
   assert(hk_render_pack_pass_aliases_va_ranges(
      &pass, &cmd.render_pack_undef_alias_va,
      cmd.render_pack.head_undef_alias_overflow));

   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
   util_dynarray_fini(&cmd.sync_pass_records);
}

static void
test_empty_clear_pass_folding(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);

   struct hk_device_memory local_mem = {0};
   struct hk_device_memory import_mem = {0};
   import_mem.alias_import = true;

   /* Placed UE5 RDG 3216x2080 RGBA16F texture (ALIAS_BIT set by vkd3d-proton). */
   struct hk_image rdg_color = make_clear_test_image(
      &local_mem, 0x10000000, 0x4000000, 3216, 2080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view rdg_view = make_clear_test_view(
      &rdg_color, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   /* Disjoint ALIAS_BIT image & overlapping ALIAS_BIT image for barrier/alias checks. */
   struct hk_image disjoint_img = make_clear_test_image(
      &local_mem, 0x20000000, 0x1000000, 512, 512,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view disjoint_view = make_clear_test_view(
      &disjoint_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_image alias_img = make_clear_test_image(
      &local_mem, 0x10000000, 0x1000000, 3216, 2080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view alias_view = make_clear_test_view(
      &alias_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   const VkClearValue clear_val = {
      .color = {.float32 = {0.1f, 0.2f, 0.3f, 1.0f}},
   };

   /* 1. Empty draws=0 LOAD_OP_CLEAR on ALIAS_BIT placed RDG texture defers with
    * keep_vdm=true, survives attachment-only and disjoint-image barriers, and
    * folds cleanly into the immediately following LOAD_OP_LOAD pass. */
   struct hk_cs *cs1 = record_render(&cmd);
   cs1->g17p_pass_ends = true;
   cs1->cr.width = 3216;
   cs1->cr.height = 2080;
   cs1->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs1;
   cmd.sync.pass_vdm = cs1;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &rdg_view,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   memcpy(cmd.state.gfx.render.color_att[0].clear_colour,
          clear_val.color.uint32, sizeof(clear_val.color.uint32));

   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == cs1);

   /* Safe barriers: attachment-only on rdg_color + SRV transition on disjoint_img. */
   const VkImageMemoryBarrier2 safe_barriers[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&rdg_color),
      },
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&disjoint_img),
      },
   };
   const VkDependencyInfo safe_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = ARRAY_SIZE(safe_barriers),
      .pImageMemoryBarriers = safe_barriers,
   };
   assert(!hk_deferred_clear_barrier_flushes(&cmd, &safe_dep));

   /* Negative barrier controls: global SHADER_READ, same-image SHADER_READ,
    * and overlapping-alias UNDEFINED barrier MUST all flush. */
   const VkMemoryBarrier2 mem_read = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo mem_read_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mem_read,
   };
   assert(hk_deferred_clear_barrier_flushes(&cmd, &mem_read_dep));

   VkImageMemoryBarrier2 same_shader_read = safe_barriers[0];
   same_shader_read.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   same_shader_read.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   const VkDependencyInfo same_read_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &same_shader_read,
   };
   assert(hk_deferred_clear_barrier_flushes(&cmd, &same_read_dep));

   VkImageMemoryBarrier2 alias_undef = safe_barriers[1];
   alias_undef.image = hk_image_to_handle(&alias_img);
   const VkDependencyInfo alias_undef_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &alias_undef,
   };
   assert(hk_deferred_clear_barrier_flushes(&cmd, &alias_undef_dep));

   /* Negative control: Pass 2 in GENERAL layout keeps deferred entry for fill. */
   VkRenderingAttachmentInfo att_load = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&rdg_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att_load,
   };
   VkRenderingInfo copy;
   VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
   const VkRenderingInfo *taken =
      hk_take_deferred_clears(&cmd, &info, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(cmd.state.deferred_clear_count == 1);
   assert(!list_is_empty(&cmd.control_streams));

   /* Negative control: Pass 2 binding another attachment aliasing rdg_color
    * MUST keep deferred entry for fill. */
   VkRenderingAttachmentInfo att_pair[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rdg_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&alias_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   VkRenderingInfo pair_info = info;
   pair_info.colorAttachmentCount = 2;
   pair_info.pColorAttachments = att_pair;
   taken = hk_take_deferred_clears(&cmd, &pair_info, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &copy);
   assert(cmd.state.deferred_clear_count == 1);
   assert(!list_is_empty(&cmd.control_streams));

   /* Negative control: different attachment in Pass 2 does NOT absorb. */
   VkRenderingAttachmentInfo other_att = att_pair[0];
   other_att.imageView = hk_image_view_to_handle(&disjoint_view);
   VkRenderingInfo other_info = info;
   other_info.renderArea.extent = (VkExtent2D){512, 512};
   other_info.pColorAttachments = &other_att;
   taken = hk_take_deferred_clears(&cmd, &other_info, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &other_info);
   assert(cmd.state.deferred_clear_count == 1);

   /* Positive fold: Pass 2 in COLOR_ATTACHMENT_OPTIMAL absorbs clear and drops
    * the empty VDM stream completely. */
   att_load.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   taken = hk_take_deferred_clears(&cmd, &info, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pColorAttachments[0].clearValue.color.float32[0] == 0.1f);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* 2. Multi-mip, multi-layer 2D_ARRAY, format-reinterpreted SRGB view folds
    * cleanly when Pass 2 matches exact (mip, layer, format) and rejects mismatch. */
   struct hk_image mip_img = make_clear_test_image(
      &local_mem, 0x30000000, 0x400000, 256, 128, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 4, 4);
   struct hk_image_view mip_view_srgb = make_clear_test_view(
      &mip_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_SRGB,
      VK_IMAGE_ASPECT_COLOR_BIT, 1, 2);
   struct hk_image_view mip_view_unorm = make_clear_test_view(
      &mip_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 1, 2);
   struct hk_image_view mip_view_other_layer = make_clear_test_view(
      &mip_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_SRGB,
      VK_IMAGE_ASPECT_COLOR_BIT, 1, 3);

   struct hk_cs *cs2 = record_render(&cmd);
   cs2->g17p_pass_ends = true;
   cs2->cr.width = 128;
   cs2->cr.height = 64;
   cs2->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs2;
   cmd.sync.pass_vdm = cs2;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {128, 64}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &mip_view_srgb,
         .vk_format = VK_FORMAT_R8G8B8A8_SRGB,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   memcpy(cmd.state.gfx.render.color_att[0].clear_colour,
          clear_val.color.uint32, sizeof(clear_val.color.uint32));
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);

   /* Mismatched format or layer must NOT absorb. */
   VkRenderingAttachmentInfo mip_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&mip_view_unorm),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo mip_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {128, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &mip_att,
   };
   assert(hk_take_deferred_clears(&cmd, &mip_info, &copy, copy_col, &copy_z,
                                  &copy_s) == &mip_info);
   mip_att.imageView = hk_image_view_to_handle(&mip_view_other_layer);
   assert(hk_take_deferred_clears(&cmd, &mip_info, &copy, copy_col, &copy_z,
                                  &copy_s) == &mip_info);

   /* Exact match absorbs and drops cs2. */
   mip_att.imageView = hk_image_view_to_handle(&mip_view_srgb);
   taken = hk_take_deferred_clears(&cmd, &mip_info, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* 3. Depth-only clear on combined D32_SFLOAT_S8_UINT folds into depth while
    * preserving stencil LOAD_OP_LOAD; stencil-only clear does not fold into
    * depth-only pass. */
   struct hk_image ds_img = make_clear_test_image(
      &local_mem, 0x40000000, 0x100000, 128, 128, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1,
      1);
   struct hk_image_view ds_view = make_clear_test_view(
      &ds_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0);

   struct hk_cs *cs3 = record_render(&cmd);
   cs3->g17p_pass_ends = true;
   cs3->cr.width = 128;
   cs3->cr.height = 128;
   cs3->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs3;
   cmd.sync.pass_vdm = cs3;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {128, 128}},
      .layer_count = 1,
      .depth_att = {
         .iview = &ds_view,
         .vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .clear_colour = {fui(0.5f), 0, 0, 0},
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].aspects == VK_IMAGE_ASPECT_DEPTH_BIT);

   VkRenderingAttachmentInfo z_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&ds_view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingAttachmentInfo s_att = z_att;
   VkRenderingInfo ds_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {128, 128}},
      .layerCount = 1,
      .pDepthAttachment = &z_att,
      .pStencilAttachment = &s_att,
   };
   taken = hk_take_deferred_clears(&cmd, &ds_info, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &copy);
   assert(taken->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pDepthAttachment->clearValue.depthStencil.depth == 0.5f);
   assert(taken->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* Stencil-only clear MUST NOT fold into a depth-only pass. */
   struct hk_cs *cs3b = record_render(&cmd);
   cs3b->g17p_pass_ends = true;
   cs3b->cr.width = 128;
   cs3b->cr.height = 128;
   cs3b->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs3b;
   cmd.sync.pass_vdm = cs3b;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {128, 128}},
      .layer_count = 1,
      .stencil_att = {
         .iview = &ds_view,
         .vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .clear_colour = {0, 0x5a, 0, 0},
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].aspects == VK_IMAGE_ASPECT_STENCIL_BIT);
   VkRenderingInfo z_only_info = ds_info;
   z_only_info.pStencilAttachment = NULL;
   assert(hk_take_deferred_clears(&cmd, &z_only_info, &copy, copy_col, &copy_z,
                                  &copy_s) == &z_only_info);
   assert(cmd.state.deferred_clear_count == 1);
   /* Clean up cs3b by absorbing it with stencil attachment. */
   taken = hk_take_deferred_clears(&cmd, &ds_info, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &copy);
   assert(taken->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pStencilAttachment->clearValue.depthStencil.stencil == 0x5a);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* 4. Negative controls: Pass 1 with resolve, external/imported ALIAS_BIT
    * image, or SPARSE_BINDING_BIT image MUST NOT defer. */
   struct hk_image ext_alias = make_clear_test_image(
      &import_mem, 0x50000000, 0x100000, 64, 64, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view ext_view = make_clear_test_view(
      &ext_alias, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_cs *cs4 = record_render(&cmd);
   cs4->g17p_pass_ends = true;
   cs4->cr.width = 64;
   cs4->cr.height = 64;
   cs4->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs4;
   cmd.sync.pass_vdm = cs4;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {64, 64}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &ext_view,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   cmd.sync.in_pass = true;
   assert(hk_optimize_empty_vdm(&cmd));
   cmd.sync.in_pass = false;
   assert(cmd.state.deferred_clear_count == 0);

   /* Sparse image must NOT defer. */
   struct hk_image sparse_img = make_clear_test_image(
      &local_mem, 0x60000000, 0x100000, 64, 64, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT, 1, 1);
   struct hk_image_view sparse_view = make_clear_test_view(
      &sparse_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_cs *cs4b = record_render(&cmd);
   cs4b->g17p_pass_ends = true;
   cs4b->cr.width = 64;
   cs4b->cr.height = 64;
   cs4b->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs4b;
   cmd.sync.pass_vdm = cs4b;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {64, 64}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &sparse_view,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   cmd.sync.in_pass = true;
   assert(hk_optimize_empty_vdm(&cmd));
   cmd.sync.in_pass = false;
   assert(cmd.state.deferred_clear_count == 0);

   /* Resolve on Pass 1 must NOT defer. */
   struct hk_cs *cs5 = record_render(&cmd);
   cs5->g17p_pass_ends = true;
   cs5->cr.width = 3216;
   cs5->cr.height = 2080;
   cs5->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs5;
   cmd.sync.pass_vdm = cs5;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &rdg_view,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .resolve_mode = VK_RESOLVE_MODE_AVERAGE_BIT,
      },
   };
   cmd.sync.in_pass = true;
   assert(hk_optimize_empty_vdm(&cmd));
   cmd.sync.in_pass = false;
   assert(cmd.state.deferred_clear_count == 0);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_pass_merge_clear_only_vdm_integration(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};
   struct hk_device_memory import_mem = {0};
   import_mem.alias_import = true;

   struct hk_image att_img = make_clear_test_image(
      &local_mem, 0x10000000, 0x100000, 3216, 2080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view att_view = make_clear_test_view(
      &att_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_image unrelated_img = make_clear_test_image(
      &local_mem, 0x20000000, 0x100000, 1024, 1024, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image alias_img = make_clear_test_image(
      &local_mem, 0x10080000, 0x080000, 1024, 1024, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image ext_img = make_clear_test_image(
      &import_mem, 0x30000000, 0x100000, 1024, 1024, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1, 1);

   /* 1. Intra-CB hk_m5_pass_merge_barrier: unrelated local image barrier keeps
    * att_available=false while still setting ordered=true; overlapping alias,
    * external image, and global memory barrier set att_available=true. */
   VkImageMemoryBarrier2 img_bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&unrelated_img),
   };
   VkDependencyInfo dep_img = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &img_bar,
   };

   cmd.pass_merge = (struct hk_pass_merge_candidate){
      .valid = true,
      .render = {
         .color_att_count = 1,
         .tilebuffer = {.nr_samples = 1},
         .color_att[0] = {
            .iview = &att_view,
            .layout = VK_IMAGE_LAYOUT_GENERAL,
         },
      },
   };
   hk_m5_pass_merge_barrier(&cmd, &dep_img);
   assert(cmd.pass_merge.valid);
   assert(cmd.pass_merge.ordered);
   assert(!cmd.pass_merge.att_available);

   /* Overlapping ALIAS_BIT image barrier MUST set att_available=true. */
   cmd.pass_merge.ordered = false;
   cmd.pass_merge.att_available = false;
   img_bar.image = hk_image_to_handle(&alias_img);
   hk_m5_pass_merge_barrier(&cmd, &dep_img);
   assert(cmd.pass_merge.valid && cmd.pass_merge.ordered &&
          cmd.pass_merge.att_available);

   /* External image barrier (even without ALIAS_BIT) MUST fail closed. */
   cmd.pass_merge.ordered = false;
   cmd.pass_merge.att_available = false;
   img_bar.image = hk_image_to_handle(&ext_img);
   hk_m5_pass_merge_barrier(&cmd, &dep_img);
   assert(cmd.pass_merge.valid && cmd.pass_merge.ordered &&
          cmd.pass_merge.att_available);

   /* Global VkMemoryBarrier2 alongside unrelated image barrier MUST set att_available=true. */
   cmd.pass_merge.ordered = false;
   cmd.pass_merge.att_available = false;
   img_bar.image = hk_image_to_handle(&unrelated_img);
   VkMemoryBarrier2 gmem = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   VkDependencyInfo dep_mixed = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &gmem,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &img_bar,
   };
   hk_m5_pass_merge_barrier(&cmd, &dep_mixed);
   assert(cmd.pass_merge.valid && cmd.pass_merge.ordered &&
          cmd.pass_merge.att_available);

   /* 2. Cross-CB hk_render_pack_note_barrier on tail & head edges. */
   hk_render_pack_reset(&cmd.render_pack);
   cmd.render_pack.tail_open = true;
   cmd.render_pack.tail_pass.color_count = 1;
   cmd.render_pack.tail_pass.att[0].image = &att_img.vk;
   cmd.render_pack.tail_pass.att[0].samples = 1;
   hk_render_pack_note_barrier(&cmd, &dep_img);
   assert(cmd.render_pack.tail_open);
   assert(cmd.render_pack.tail_dep == HK_M5_MERGE_DEP_ORDERED);
   assert(!cmd.render_pack.tail_att_available);
   assert(cmd.render_pack.tail_att_not_visible);

   /* Global memory barrier on tail edge MUST set tail_att_available=true. */
   hk_render_pack_note_barrier(&cmd, &dep_mixed);
   assert(cmd.render_pack.tail_att_available);
   assert(!cmd.render_pack.tail_att_not_visible);

   /* Head edge tracks unrelated image barrier in head_att_avail_images without
    * setting head_att_avail_global, while global barrier sets head_att_avail_global. */
   hk_render_pack_reset(&cmd.render_pack);
   util_dynarray_clear(&cmd.render_pack_undef_alias_va);
   util_dynarray_clear(&cmd.render_pack_undef_alias_images);
   cmd.render_pack.head_open = true;
   img_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   img_bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
   img_bar.image = hk_image_to_handle(&att_img);
   hk_render_pack_note_barrier(&cmd, &dep_img);
   assert(!cmd.render_pack.head_att_avail_global);
   assert(cmd.render_pack.head_att_avail_count == 1);
   assert(cmd.render_pack.head_att_avail_images[0] == &att_img.vk);
   assert(!cmd.render_pack.head_undef_alias_overflow);
   assert(!cmd.render_pack.head_undef_alias_images_overflow);
   assert(util_dynarray_num_elements(&cmd.render_pack_undef_alias_images,
                                     const struct vk_image *) == 1);

   /* Verify Part D via real hk_render_pack_note_barrier state: own whole CLEAR
    * passes while LOAD rejects. */
   struct hk_render_pack_pass hp = {0};
   hp.color_count = 1;
   hp.att[0].image = &att_img.vk;
   hp.att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
   hp.att[0].whole_attachment = true;
   assert(!hk_render_pack_pass_aliases_va_ranges_ex(
      &hp, &cmd.render_pack_undef_alias_va,
      &cmd.render_pack_undef_alias_images,
      cmd.render_pack.head_undef_alias_overflow,
      cmd.render_pack.head_undef_alias_images_overflow));
   hp.att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   assert(hk_render_pack_pass_aliases_va_ranges_ex(
      &hp, &cmd.render_pack_undef_alias_va,
      &cmd.render_pack_undef_alias_images,
      cmd.render_pack.head_undef_alias_overflow,
      cmd.render_pack.head_undef_alias_images_overflow));

   /* 3. Descriptor bind / push during ordered continuation respects
    * m5_ordered_needs_att_split (no spurious split when !att_available). */
   struct hk_cs *cont_cs = record_render(&cmd);
   cont_cs->m5_ordered = true;
   cont_cs->m5_att_available = false;
   cont_cs->m5_layout_proof = false;
   cont_cs->m5_ordered_needs_att_split = false;
   cmd.current_cs.gfx = cont_cs;
   cmd.state.gfx.render = cmd.pass_merge.render;
   cmd.state.m5_ordered_split = false;
   hk_m5_pass_merge_note_set_bind(&cmd);
   hk_m5_pass_merge_note_push(&cmd, &att_view);
   assert(!cmd.state.m5_ordered_split);

   cont_cs->m5_ordered_needs_att_split = true;
   hk_m5_pass_merge_note_set_bind(&cmd);
   assert(cmd.state.m5_ordered_split);
   cmd.state.m5_ordered_split = false;
   hk_m5_pass_merge_note_push(&cmd, &att_view);
   assert(cmd.state.m5_ordered_split);

   /* 4. End-to-end Part A + Part C through hk_CmdBeginRendering: a kept
    * clear-only empty VDM (deferred_clear[0].vdm_cs == cont_cs) followed by an
    * unrelated local image barrier and a GENERAL + descriptor_buffer LOAD_OP_LOAD
    * pass reopens cont_cs directly, consumes deferred_clear_count=0, and sets
    * m5_ordered=true / m5_att_available=false / m5_ordered_needs_att_split=false. */
   cmd.current_cs.gfx = NULL;
   cont_cs->m5_continued_pass = false;
   cont_cs->m5_ordered = false;
   cont_cs->m5_att_available = false;
   cont_cs->m5_ordered_needs_att_split = false;
   cont_cs->stats.cmds = 0;
   cont_cs->cr.width = 3216;
   cont_cs->cr.height = 2080;
   cont_cs->cr.process_empty_tiles = true;
   cont_cs->tib.nr_samples = 1;
   cmd.state.gfx.descriptors.buffer_active = 1;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &att_img,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = cont_cs,
   };
   cmd.pass_merge = (struct hk_pass_merge_candidate){
      .valid = true,
      .cs = cont_cs,
      .resume_current = cont_cs->current,
      .after_current = cont_cs->current,
      .end = cont_cs->end,
      .next_seq = cmd.sync.next_seq,
      .sync_epoch = cmd.sync.epoch,
      .render = {
         .area = {.offset = {0, 0}, .extent = {3216, 2080}},
         .layer_count = 1,
         .color_att_count = 1,
         .tilebuffer = {.nr_samples = 1},
         .cr = {.width = 3216, .height = 2080, .whole_attachments = true},
         .zls_precise = true,
         .color_att[0] = {
            .iview = &att_view,
            .layout = VK_IMAGE_LAYOUT_GENERAL,
            .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      },
   };
   img_bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   img_bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
   img_bar.image = hk_image_to_handle(&unrelated_img);
   hk_m5_pass_merge_barrier(&cmd, &dep_img);
   assert(cmd.pass_merge.valid && cmd.pass_merge.ordered &&
          !cmd.pass_merge.att_available);

   VkRenderingAttachmentInfo next_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&att_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo next_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &next_att,
   };
   cmd.render_pack.head_open = false;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(&cmd), &next_rp);
   assert(cmd.current_cs.gfx == cont_cs);
   assert(cmd.state.deferred_clear_count == 0);
   assert(cont_cs->m5_continued_pass);
   assert(cont_cs->m5_ordered);
   assert(!cont_cs->m5_att_available);
   assert(!cont_cs->m5_ordered_needs_att_split);
   cmd.sync.in_pass = false;
   cmd.state.gfx.descriptors.buffer_active = 0;

   /* 5. Continued empty pass (m5_continued_pass=true, cmds=0) stays intact in
    * hk_optimize_empty_vdm() rather than running clear_attachment_as_image(). */
   cont_cs->stats.cmds = 0;
   cmd.sync.pass_vdm = cont_cs;
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(!list_is_empty(&cmd.control_streams));
   cmd.current_cs.gfx = NULL;

   /* 6. hk_render_pack_end_cmd replaces stale "deferred clear" tail_why with
    * "later stream" when trailing compute ended the CB and deferred_clear_count==0. */
   struct hk_cs *cdm_cs = calloc(1, sizeof(*cdm_cs));
   assert(cdm_cs != NULL);
   cdm_cs->type = HK_CS_CDM;
   cdm_cs->cmd = &cmd;
   list_addtail(&cdm_cs->node, &cmd.control_streams);
   struct hk_cs *cdm_cs2 = calloc(1, sizeof(*cdm_cs2));
   assert(cdm_cs2 != NULL);
   cdm_cs2->type = HK_CS_CDM;
   cdm_cs2->cmd = &cmd;
   list_addtail(&cdm_cs2->node, &cmd.control_streams);
   cmd.render_pack.tail_open = false;
   cmd.render_pack.tail_why = "deferred clear";
   cmd.state.deferred_clear_count = 0;
   hk_render_pack_end_cmd(&cmd);
   assert(!cmd.render_pack.tail);
   assert(cmd.render_pack.tail_why &&
          !strcmp(cmd.render_pack.tail_why, "later stream"));

   /* 7. End-to-end Blocker 1 check via hk_CmdBeginRendering:
    * Pass 0 (cs0, imgA) -> Pass 1 (cs1, imgB) -> unrelated ALIAS_BIT
    * VkImageMemoryBarrier2 on imgA -> merged Pass 2 (imgB) must clamp
    * dep[VDM].cut (FS) and dep_ta[VDM].cut (VS bloom) to cs0! */
   {
      list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      hk_sync_reset(&cmd);
      hk_render_pack_reset(&cmd.render_pack);
      cmd.current_cs.gfx = NULL;
      cmd.state.deferred_clear_count = 0;

      hk_sync_begin_rendering(&cmd, false);
      struct hk_cs *cs0 = record_render(&cmd);
      cs0->sync.att_bloom = hk_image_att_bloom(&unrelated_img.vk);
      hk_sync_end_rendering(&cmd, false);

      hk_sync_begin_rendering(&cmd, false);
      struct hk_cs *cs1 = record_render(&cmd);
      cs1->sync.att_bloom = hk_image_att_bloom(&att_img.vk);
      cs1->stats.cmds = 0;
      cs1->cr.width = 3216;
      cs1->cr.height = 2080;
      cs1->cr.process_empty_tiles = true;
      cs1->tib.nr_samples = 1;
      hk_sync_end_rendering(&cmd, false);
      assert(cs1->sync.dep[HK_SYNC_VDM].cut == NULL);

      cmd.state.gfx.descriptors.buffer_active = 1;
      cmd.state.deferred_clear_count = 1;
      cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
         .image = &att_img,
         .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
         .vdm_cs = cs1,
      };
      cmd.pass_merge = (struct hk_pass_merge_candidate){
         .valid = true,
         .cs = cs1,
         .resume_current = cs1->current,
         .after_current = cs1->current,
         .end = cs1->end,
         .next_seq = cmd.sync.next_seq,
         .sync_epoch = cmd.sync.epoch,
         .render = {
            .area = {.offset = {0, 0}, .extent = {3216, 2080}},
            .layer_count = 1,
            .color_att_count = 1,
            .tilebuffer = {.nr_samples = 1},
            .cr = {.width = 3216, .height = 2080, .whole_attachments = true},
            .zls_precise = true,
            .color_att[0] = {
               .iview = &att_view,
               .layout = VK_IMAGE_LAYOUT_GENERAL,
               .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
               .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            },
         },
      };

      VkImageMemoryBarrier2 bar_a = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&unrelated_img),
      };
      VkDependencyInfo dep_a = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_a,
      };
      hk_sync_pipeline_barrier_info(&cmd, &dep_a, true);
      hk_m5_pass_merge_barrier(&cmd, &dep_a);
      cmd.pass_merge.sync_epoch = cmd.sync.epoch;
      assert(cmd.pass_merge.valid && cmd.pass_merge.ordered &&
             !cmd.pass_merge.att_available);
      assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut ==
             cs1);
      assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_VDM].cut ==
             cs1);

      cmd.render_pack.head_open = false;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(&cmd), &next_rp);
      assert(cmd.current_cs.gfx == cs1);
      assert(cs1->sync.dep[HK_SYNC_VDM].cut == cs0);
      hk_sync_vertex_images_bloom(&cmd, cs1,
                                  hk_image_att_bloom(&unrelated_img.vk));
      assert(cs1->sync.dep_ta[HK_SYNC_VDM].cut == cs0);
      cmd.sync.in_pass = false;
      cmd.current_cs.gfx = NULL;
      cmd.state.gfx.descriptors.buffer_active = 0;
   }

   /* 8. hk_render_pack_att_whole_level() tightening via hk_render_pack_begin():
    * mip_levels > 1, partial array_layers, and single-aspect D32S8 must set
    * whole_attachment = false, while full single-mip/all-layers and paired
    * D32S8 depth+stencil set whole_attachment = true. */
   {
      struct hk_image mip_img = make_clear_test_image(
         &local_mem, 0x40000000, 0x100000, 512, 512,
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 2, 1);
      struct hk_image_view mip_view = make_clear_test_view(
         &mip_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

      struct hk_image arr_img = make_clear_test_image(
         &local_mem, 0x41000000, 0x100000, 512, 512,
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 2);
      struct hk_image_view arr_view = make_clear_test_view(
         &arr_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
      arr_view.vk.layer_count = 2;

      struct hk_image ds_img = make_clear_test_image(
         &local_mem, 0x42000000, 0x100000, 512, 512,
         VK_FORMAT_D32_SFLOAT_S8_UINT,
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
         VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
      struct hk_image_view ds_view = make_clear_test_view(
         &ds_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT_S8_UINT,
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0);

      VkRenderingAttachmentInfo col = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&mip_view),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.offset = {0, 0}, .extent = {512, 512}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &col,
      };
      list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      hk_sync_reset(&cmd);
      hk_render_pack_reset(&cmd.render_pack);
      cmd.render_pack.head_open = true;
      hk_render_pack_begin(&cmd, &rp);
      assert(cmd.render_pack.head);
      assert(!cmd.render_pack.head_pass.att[0].whole_attachment);

      col.imageView = hk_image_view_to_handle(&arr_view);
      hk_render_pack_reset(&cmd.render_pack);
      cmd.render_pack.head_open = true;
      hk_render_pack_begin(&cmd, &rp);
      assert(cmd.render_pack.head);
      assert(!cmd.render_pack.head_pass.att[0].whole_attachment);

      rp.layerCount = 2;
      hk_render_pack_reset(&cmd.render_pack);
      cmd.render_pack.head_open = true;
      hk_render_pack_begin(&cmd, &rp);
      assert(cmd.render_pack.head);
      assert(cmd.render_pack.head_pass.att[0].whole_attachment);

      VkRenderingAttachmentInfo d_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&ds_view),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      rp.layerCount = 1;
      rp.colorAttachmentCount = 0;
      rp.pColorAttachments = NULL;
      rp.pDepthAttachment = &d_att;
      rp.pStencilAttachment = NULL;
      hk_render_pack_reset(&cmd.render_pack);
      cmd.render_pack.head_open = true;
      hk_render_pack_begin(&cmd, &rp);
      assert(cmd.render_pack.head);
      assert(!cmd.render_pack.head_pass.att[HK_RENDER_PACK_DEPTH].whole_attachment);

      rp.pStencilAttachment = &d_att;
      hk_render_pack_reset(&cmd.render_pack);
      cmd.render_pack.head_open = true;
      hk_render_pack_begin(&cmd, &rp);
      assert(cmd.render_pack.head);
      assert(cmd.render_pack.head_pass.att[HK_RENDER_PACK_DEPTH].whole_attachment);
      assert(cmd.render_pack.head_pass.att[HK_RENDER_PACK_STENCIL].whole_attachment);
   }

   if (cmd.m5_pushed_images)
      _mesa_set_destroy(cmd.m5_pushed_images, NULL);
   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_local_att_narrowing_and_chaining(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};
   struct hk_image placed_rt = make_clear_test_image(
      &local_mem, 0x10000000, 0x4000000, 3216, 2080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view placed_view = make_clear_test_view(
      &placed_rt, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_image shadow_img = make_clear_test_image(
      &local_mem, 0x20000000, 0x1000000, 1024, 1024,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);

   /* 1. Intra-CB: vkd3d-proton tiler_renderpass_barriers (COLOR_OUT[COL_W] ->
    * COLOR_OUT[COL_R|COL_W]) + unrelated ShadowMap SRV barrier on an ALIAS_BIT
    * placed RT merges cleanly (att_available stays false, local stages tracked). */
   const VkMemoryBarrier2 tiler_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo tiler_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &tiler_bar,
   };
   const VkImageMemoryBarrier2 shadow_bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&shadow_img),
   };
   const VkDependencyInfo shadow_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &shadow_bar,
   };

   struct hk_cs *cs1 = record_render(&cmd);
   cs1->cr.width = 3216;
   cs1->cr.height = 2080;
   cs1->tib.nr_samples = 1;
   cmd.state.gfx.descriptors.buffer_active = 1;
   cmd.pass_merge = (struct hk_pass_merge_candidate){
      .valid = true,
      .cs = cs1,
      .resume_current = cs1->current,
      .after_current = cs1->current,
      .end = cs1->end,
      .next_seq = cmd.sync.next_seq,
      .sync_epoch = cmd.sync.epoch,
      .render = {
         .area = {.offset = {0, 0}, .extent = {3216, 2080}},
         .layer_count = 1,
         .color_att_count = 1,
         .tilebuffer = {.nr_samples = 1},
         .cr = {.width = 3216, .height = 2080, .whole_attachments = true},
         .zls_precise = true,
         .color_att[0] = {
            .iview = &placed_view,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      },
   };

   hk_m5_pass_merge_barrier(&cmd, &tiler_dep);
   assert(cmd.pass_merge.valid);
   assert(!cmd.pass_merge.ordered);
   assert(!cmd.pass_merge.att_available);
   assert(cmd.pass_merge.att_local_avail_stages != 0);

   hk_m5_pass_merge_barrier(&cmd, &shadow_dep);
   assert(cmd.pass_merge.valid);
   assert(cmd.pass_merge.ordered);
   assert(!cmd.pass_merge.att_available);
   assert((cmd.pass_merge.att_local_avail_stages &
           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) != 0);

   /* Pass 2 merges cleanly into cs1 despite ALIAS_BIT on placed_rt! */
   VkRenderingAttachmentInfo next_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&placed_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo next_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &next_att,
   };
   cmd.render_pack.head_open = false;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(&cmd), &next_rp);
   assert(cmd.current_cs.gfx == cs1);
   assert(cs1->m5_continued_pass);
   assert(cs1->m5_ordered);
   assert(!cs1->m5_att_available);
   assert(cs1->m5_att_local_avail_stages != 0);
   cmd.sync.in_pass = false;
   cmd.current_cs.gfx = NULL;

   /* 2. Chaining invariant across merged passes: cs1 carries
    * m5_att_local_avail_stages; a subsequent global COLOR_OUT[0] ->
    * FRAGMENT_SHADER[SHADER_READ] barrier MUST promote att_available=true and
    * cause Pass 3 on the ALIAS_BIT RT to refuse merge! */
   cmd.pass_merge.valid = true;
   cmd.pass_merge.cs = cs1;
   cmd.pass_merge.resume_current = cs1->current;
   cmd.pass_merge.after_current = cs1->current;
   cmd.pass_merge.end = cs1->end;
   cmd.pass_merge.next_seq = cmd.sync.next_seq;
   cmd.pass_merge.sync_epoch = cmd.sync.epoch;
   cmd.pass_merge.ordered = false;
   cmd.pass_merge.att_available = false;
   cmd.pass_merge.att_local_avail_stages = cs1->m5_att_local_avail_stages;

   const VkMemoryBarrier2 chain_vis = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo chain_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &chain_vis,
   };
   hk_m5_pass_merge_barrier(&cmd, &chain_dep);
   assert(cmd.pass_merge.valid);
   assert(cmd.pass_merge.ordered);
   assert(cmd.pass_merge.att_available);

   /* 3. Cross-CB render pack tail/head chaining:
    * CB A tail has tiler_dep (local-only) -> tail_att_available == false,
    * tail_att_local_avail_stages != 0.
    * CB B head has only shadow_dep (unrelated local image) -> resolves edge to
    * promotes == false (keeping its execution-chain edge) -> boundary accepts
    * ALIAS_BIT RT.
    * CB C head has global chain_dep (COLOR_OUT[0] -> FS[SHADER_READ]) ->
    * promotes att_available -> boundary refuses "ordered with an aliasable image". */
   struct hk_cmd_buffer cmd_a = {0}, cmd_b = {0}, cmd_c = {0};
   cmd_a.vk.base.device = cmd_b.vk.base.device = cmd_c.vk.base.device = &dev.vk;
   cmd_a.vk.pool = cmd_b.vk.pool = cmd_c.vk.pool = &pool.vk;
   cmd_a.vk.level = cmd_b.vk.level = cmd_c.vk.level =
      VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd_a.control_streams);
   list_inithead(&cmd_b.control_streams);
   list_inithead(&cmd_c.control_streams);
   cmd_a.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd_a.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   cmd_b.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd_b.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   cmd_c.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd_c.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd_a.render_pack);
   hk_render_pack_reset(&cmd_b.render_pack);
   hk_render_pack_reset(&cmd_c.render_pack);

   cmd_a.render_pack.tail_open = true;
   cmd_a.render_pack.tail_pass.color_count = 1;
   cmd_a.render_pack.tail_pass.area = (VkRect2D){{0, 0}, {3216, 2080}};
   cmd_a.render_pack.tail_pass.layer_count = 1;
   cmd_a.render_pack.tail_pass.layout_proof = true;
   cmd_a.render_pack.tail_pass.att[0] = (struct hk_render_pack_att){
      .iview = &placed_view,
      .image = &placed_rt.vk,
      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .samples = 1,
      .aliasable = true,
   };
   hk_render_pack_note_barrier(&cmd_a, &tiler_dep);
   assert(!cmd_a.render_pack.tail_att_available);
   assert(cmd_a.render_pack.tail_att_local_avail_stages != 0);
   cmd_a.render_pack.tail = true;
   static uint8_t fake_term[16];
   cmd_a.render_pack.terminate = fake_term;

   cmd_b.render_pack.head_open = true;
   hk_render_pack_note_barrier(&cmd_b, &shadow_dep);
   hk_render_pack_begin(&cmd_b, &next_rp);
   assert(cmd_b.render_pack.head);
   assert(!cmd_b.render_pack.head_att_available);
   assert(cmd_b.render_pack.head_chain_count == 1);
   assert(!cmd_b.render_pack.head_chain[0].promotes);

   cmd_c.render_pack.head_open = true;
   hk_render_pack_note_barrier(&cmd_c, &chain_dep);
   hk_render_pack_begin(&cmd_c, &next_rp);
   assert(cmd_c.render_pack.head);
   assert(cmd_c.render_pack.head_chain_count == 1);
   assert(cmd_c.render_pack.head_chain[0].promotes);
   assert(cmd_c.render_pack.head_chain[0].src ==
          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);

   static uint8_t streams_a[256 * 1024], streams_b[256 * 1024],
      streams_c[256 * 1024];
   cmd_a.uploader.streams.map = streams_a;
   cmd_a.uploader.streams.capacity = sizeof(streams_a);
   cmd_b.uploader.streams.map = streams_b;
   cmd_b.uploader.streams.capacity = sizeof(streams_b);
   cmd_c.uploader.streams.map = streams_c;
   cmd_c.uploader.streams.capacity = sizeof(streams_c);
   struct hk_cs *cs_a = record_render(&cmd_a);
   struct hk_cs *cs_b = record_render(&cmd_b);
   struct hk_cs *cs_c = record_render(&cmd_c);
   cs_a->tib.nr_samples = cs_b->tib.nr_samples = cs_c->tib.nr_samples = 1;
   cs_a->cr.width = cs_b->cr.width = cs_c->cr.width = 3216;
   cs_a->cr.height = cs_b->cr.height = cs_c->cr.height = 2080;

   struct hk_render_pack_run_state run;
   hk_render_pack_run_start(&run, &cmd_a, cs_a);
   /* CB A (tiler local barrier) + CB B (unrelated shadow barrier) -> ALLOWED! */
   assert(hk_render_pack_boundary(&run, &cmd_a, &cmd_b, cs_b, cs_a) == NULL);
   /* CB A (tiler local barrier) + CB C (global COLOR_OUT->FS chain) -> REFUSED! */
   const char *why_c = hk_render_pack_boundary(&run, &cmd_a, &cmd_c, cs_c, cs_a);
   assert(why_c && !strcmp(why_c, "ordered with an aliasable image"));

   /* 5. Blocker 1 reproducer: 2-CB run where CB A tail sets local-avail and
    * CB B (no head barrier) merges Render1 -> intra-CB COLOR_OUT[0] ->
    * FRAGMENT_SHADER[SHADER_READ] -> Render2 into cs_b (m5_ordered=true,
    * m5_att_available=false). Packing A+B MUST promote att_available and refuse
    * both ALIAS_BIT and GENERAL-layout passes! */
   {
      struct hk_cmd_buffer cmd_b_intra = {0};
      cmd_b_intra.vk.base.device = &dev.vk;
      cmd_b_intra.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      cmd_b_intra.vk.pool = &pool.vk;
      cmd_b_intra.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      list_inithead(&cmd_b_intra.control_streams);
      cmd_b_intra.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
      cmd_b_intra.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
      hk_render_pack_reset(&cmd_b_intra.render_pack);
      static uint8_t streams_bi[256 * 1024];
      cmd_b_intra.uploader.streams.map = streams_bi;
      cmd_b_intra.uploader.streams.capacity = sizeof(streams_bi);

      /* Record CB B head with NO head barrier. */
      cmd_b_intra.render_pack.head_open = true;
      hk_render_pack_begin(&cmd_b_intra, &next_rp);
      assert(cmd_b_intra.render_pack.head);
      assert(cmd_b_intra.render_pack.head_chain_count == 0);

      /* Pass 1 -> intra-CB COLOR_OUT[0] -> FS[SHADER_READ] -> Pass 2 merged
       * into cs_bi. Inside CB B alone, att_local_avail_stages == 0 so
       * m5_att_available == false, while m5_chain records the promoting edge. */
      struct hk_cs *cs_bi = record_render(&cmd_b_intra);
      cs_bi->tib.nr_samples = 1;
      cs_bi->cr.width = 3216;
      cs_bi->cr.height = 2080;
      cmd_b_intra.pass_merge = (struct hk_pass_merge_candidate){
         .valid = true,
         .cs = cs_bi,
         .resume_current = cs_bi->current,
         .after_current = cs_bi->current,
         .end = cs_bi->end,
         .next_seq = cmd_b_intra.sync.next_seq,
         .sync_epoch = cmd_b_intra.sync.epoch,
         .render = cmd.pass_merge.render,
      };
      hk_m5_pass_merge_barrier(&cmd_b_intra, &chain_dep);
      assert(cmd_b_intra.pass_merge.ordered);
      assert(!cmd_b_intra.pass_merge.att_available);
      assert(cmd_b_intra.pass_merge.chain.count == 1);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(&cmd_b_intra), &next_rp);
      assert(cmd_b_intra.current_cs.gfx == cs_bi);
      assert(cs_bi->m5_ordered && !cs_bi->m5_att_available);
      assert(cs_bi->m5_chain.count == 1);
      cmd_b_intra.sync.in_pass = false;
      cmd_b_intra.current_cs.gfx = NULL;

      /* A (tail local-avail) + B (intra-CB COLOR_OUT->FS) MUST refuse! */
      struct hk_render_pack_run_state run_bi;
      hk_render_pack_run_start(&run_bi, &cmd_a, cs_a);
      const char *why_bi =
         hk_render_pack_boundary(&run_bi, &cmd_a, &cmd_b_intra, cs_bi, cs_a);
      assert(why_bi && !strcmp(why_bi, "ordered with an aliasable image"));

      /* Same refusal for GENERAL layout (non-ALIAS_BIT, layout_proof=false). */
      cmd_a.render_pack.tail_pass.att[0].aliasable = false;
      cmd_a.render_pack.tail_pass.att[0].layout = VK_IMAGE_LAYOUT_GENERAL;
      cmd_a.render_pack.tail_pass.layout_proof = false;
      cmd_b_intra.render_pack.head_pass.att[0].aliasable = false;
      cmd_b_intra.render_pack.head_pass.att[0].layout = VK_IMAGE_LAYOUT_GENERAL;
      cmd_b_intra.render_pack.head_pass.layout_proof = false;
      why_bi =
         hk_render_pack_boundary(&run_bi, &cmd_a, &cmd_b_intra, cs_bi, cs_a);
      assert(why_bi &&
             !strcmp(why_bi, "ordered without attachment-only layouts"));

      /* Restore cmd_a to ALIAS_BIT + COLOR_ATTACHMENT_OPTIMAL. */
      cmd_a.render_pack.tail_pass.att[0].aliasable = true;
      cmd_a.render_pack.tail_pass.att[0].layout =
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      cmd_a.render_pack.tail_pass.layout_proof = true;

      /* Fail-closed fallback: synthetic m5_ordered=true with empty m5_chain
       * MUST still promote when prev_local != 0. */
      cmd_b_intra.render_pack.head_pass.att[0].aliasable = true;
      cmd_b_intra.render_pack.head_pass.att[0].layout =
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      cmd_b_intra.render_pack.head_pass.layout_proof = true;
      hk_pass_merge_chain_reset(&cs_bi->m5_chain);
      why_bi =
         hk_render_pack_boundary(&run_bi, &cmd_a, &cmd_b_intra, cs_bi, cs_a);
      assert(why_bi && !strcmp(why_bi, "ordered with an aliasable image"));

      /* Multi-hop head + intra-CB inside CB B:
       * head COLOR_OUT[0] -> EARLY_Z[0] + intra-CB EARLY_Z[0] -> FS[SHADER_READ]
       * MUST replay head_chain BEFORE bs->m5_chain and refuse! */
      const VkMemoryBarrier2 col_to_ez = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         .dstAccessMask = 0,
      };
      const VkDependencyInfo col_to_ez_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &col_to_ez,
      };
      list_del(&cs_bi->node);
      hk_sync_reset(&cmd_b_intra);
      hk_render_pack_reset(&cmd_b_intra.render_pack);
      cmd_b_intra.render_pack.head_open = true;
      hk_render_pack_note_barrier(&cmd_b_intra, &col_to_ez_dep);
      hk_render_pack_begin(&cmd_b_intra, &next_rp);
      assert(cmd_b_intra.render_pack.head);
      list_addtail(&cs_bi->node, &cmd_b_intra.control_streams);
      hk_pass_merge_chain_reset(&cs_bi->m5_chain);
      hk_pass_merge_chain_add(&cs_bi->m5_chain,
                              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
                              VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, true);
      why_bi =
         hk_render_pack_boundary(&run_bi, &cmd_a, &cmd_b_intra, cs_bi, cs_a);
      assert(why_bi && !strcmp(why_bi, "ordered with an aliasable image"));

      list_for_each_entry_safe(struct hk_cs, cs, &cmd_b_intra.control_streams,
                               node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_fini(&cmd_b_intra.sync_pass_records);
      util_dynarray_fini(&cmd_b_intra.render_pack_undef_alias_va);
      util_dynarray_fini(&cmd_b_intra.render_pack_undef_alias_images);
   }

   /* 6. Blocker 2 reproducers: 3-CB execution-dependency chaining across
    * srcAccessMask == 0 local_only and unrelated local image barriers in:
    *   (a) CB B head (COLOR_OUT[0] -> EARLY_Z[0]),
    *   (b) timestamp-only middle CB (COLOR_OUT[0] -> EARLY_Z[0]),
    *   (c) CB B head unrelated local image (COLOR_OUT[0] -> COMPUTE_SHADER[0]),
    *   (d) timestamp-only middle CB unrelated local image (COLOR_OUT[0] -> COMPUTE_SHADER[0]),
    *   (e) CB B tail (COLOR_OUT[0] -> EARLY_Z[0]),
    *   (f) CB B intra-CB merged stream (COLOR_OUT[0] -> EARLY_Z[0]),
    *   (g) CB B tail visibility barrier (COLOR_OUT[0] -> FS[SHADER_READ]) -> CB C (no barrier). */
   {
      const VkMemoryBarrier2 col_to_ez = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         .dstAccessMask = 0,
      };
      const VkDependencyInfo col_to_ez_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &col_to_ez,
      };
      const VkMemoryBarrier2 ez_to_fs = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo ez_to_fs_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &ez_to_fs,
      };
      const VkImageMemoryBarrier2 unrelated_to_cs = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = 0,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&shadow_img),
      };
      const VkDependencyInfo unrelated_to_cs_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &unrelated_to_cs,
      };
      const VkMemoryBarrier2 cs_vs_to_fs = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo cs_vs_to_fs_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_vs_to_fs,
      };

      struct hk_cmd_buffer mid = {0}, tail_c = {0}, ts_cb = {0};
      mid.vk.base.device = tail_c.vk.base.device = ts_cb.vk.base.device =
         &dev.vk;
      mid.vk.base.type = tail_c.vk.base.type = ts_cb.vk.base.type =
         VK_OBJECT_TYPE_COMMAND_BUFFER;
      mid.vk.pool = tail_c.vk.pool = ts_cb.vk.pool = &pool.vk;
      mid.vk.level = tail_c.vk.level = ts_cb.vk.level =
         VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      list_inithead(&mid.control_streams);
      list_inithead(&tail_c.control_streams);
      list_inithead(&ts_cb.control_streams);
      mid.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
      mid.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
      tail_c.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
      tail_c.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
      ts_cb.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
      ts_cb.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
      static uint8_t streams_mid[256 * 1024], streams_tc[256 * 1024],
         streams_ts[64 * 1024];
      mid.uploader.streams.map = streams_mid;
      mid.uploader.streams.capacity = sizeof(streams_mid);
      tail_c.uploader.streams.map = streams_tc;
      tail_c.uploader.streams.capacity = sizeof(streams_tc);
      ts_cb.uploader.streams.map = streams_ts;
      ts_cb.uploader.streams.capacity = sizeof(streams_ts);

      struct hk_cs *cs_mid = record_render(&mid);
      struct hk_cs *cs_tc = record_render(&tail_c);
      cs_mid->tib.nr_samples = cs_tc->tib.nr_samples = 1;
      cs_mid->cr.width = cs_tc->cr.width = 3216;
      cs_mid->cr.height = cs_tc->cr.height = 2080;
      /* Detach streams and reset sync so hk_render_pack_begin() sees a clean
       * head for each sub-case below; destroy cs_mid/cs_tc explicitly at end. */
      list_del(&cs_mid->node);
      list_del(&cs_tc->node);
      hk_sync_reset(&mid);
      hk_sync_reset(&tail_c);

      /* Bare CDM timestamp carrier for timestamp-only middle CB. */
      struct hk_cs *cs_ts = hk_cmd_buffer_get_cs(&ts_cb, true /* compute */);
      assert(cs_ts);
      cs_ts->timestamp.end.handle = 1;
      cs_ts->sync.kind = HK_SYNC_STAMP;
      ts_cb.current_cs.cs = NULL;

      /* (a) 3-CB head COLOR_OUT[0] -> EARLY_Z[0] -> CB C EARLY_Z[0] -> FS[SHADER_READ] */
      hk_render_pack_reset(&mid.render_pack);
      mid.render_pack.head_open = true;
      hk_render_pack_note_barrier(&mid, &col_to_ez_dep);
      hk_render_pack_begin(&mid, &next_rp);
      assert(mid.render_pack.head);
      mid.render_pack.tail = true;
      mid.render_pack.tail_pass = cmd_a.render_pack.tail_pass;
      mid.render_pack.terminate = fake_term;

      hk_render_pack_reset(&tail_c.render_pack);
      tail_c.render_pack.head_open = true;
      hk_render_pack_note_barrier(&tail_c, &ez_to_fs_dep);
      hk_render_pack_begin(&tail_c, &next_rp);
      assert(tail_c.render_pack.head);

      struct hk_render_pack_run_state r;
      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      assert(hk_render_pack_boundary(&r, &cmd_a, &mid, cs_mid, cs_a) == NULL);
      hk_render_pack_run_join(&r, &cmd_a, &mid, cs_mid);
      assert((r.att_local_avail_stages &
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT) != 0);
      const char *why = hk_render_pack_boundary(&r, &mid, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      /* (b) Timestamp-only middle CB COLOR_OUT[0] -> EARLY_Z[0] -> CB C EARLY_Z[0] -> FS */
      hk_render_pack_reset(&ts_cb.render_pack);
      ts_cb.render_pack.head_open = true;
      hk_render_pack_note_barrier(&ts_cb, &col_to_ez_dep);
      assert(hk_render_pack_is_timestamp_only_cb(&ts_cb, NULL));

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      hk_render_pack_run_note_tail(&r, &cmd_a);
      assert(hk_render_pack_ts_cb_compatible(&ts_cb,
                                             &tail_c.render_pack.head_pass, &r));
      assert((r.att_local_avail_stages &
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT) != 0);
      why = hk_render_pack_boundary(&r, &cmd_a, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      /* (c) 3-CB head unrelated local image COLOR_OUT[0] -> COMPUTE[0] ->
       * CB C (COMPUTE | VERTEX)[0] -> FS[SHADER_READ] */
      hk_render_pack_reset(&mid.render_pack);
      mid.render_pack.head_open = true;
      hk_render_pack_note_barrier(&mid, &unrelated_to_cs_dep);
      hk_render_pack_begin(&mid, &next_rp);
      assert(mid.render_pack.head);
      assert(mid.render_pack.head_chain_count == 1);
      assert(!mid.render_pack.head_chain[0].promotes);
      mid.render_pack.tail = true;
      mid.render_pack.tail_pass = cmd_a.render_pack.tail_pass;
      mid.render_pack.terminate = fake_term;

      hk_render_pack_reset(&tail_c.render_pack);
      tail_c.render_pack.head_open = true;
      hk_render_pack_note_barrier(&tail_c, &cs_vs_to_fs_dep);
      hk_render_pack_begin(&tail_c, &next_rp);

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      assert(hk_render_pack_boundary(&r, &cmd_a, &mid, cs_mid, cs_a) == NULL);
      hk_render_pack_run_join(&r, &cmd_a, &mid, cs_mid);
      assert((r.att_local_avail_stages &
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) != 0);
      why = hk_render_pack_boundary(&r, &mid, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      /* (d) Timestamp-only middle CB unrelated local image COLOR_OUT[0] ->
       * COMPUTE[0] -> CB C (COMPUTE | VERTEX)[0] -> FS[SHADER_READ] */
      hk_render_pack_reset(&ts_cb.render_pack);
      ts_cb.render_pack.head_open = true;
      hk_render_pack_note_barrier(&ts_cb, &unrelated_to_cs_dep);
      assert(hk_render_pack_is_timestamp_only_cb(&ts_cb, NULL));

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      hk_render_pack_run_note_tail(&r, &cmd_a);
      assert(hk_render_pack_ts_cb_compatible(&ts_cb,
                                             &tail_c.render_pack.head_pass, &r));
      assert(!r.att_available);
      assert((r.att_local_avail_stages &
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) != 0);
      why = hk_render_pack_boundary(&r, &cmd_a, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      /* (e) 3-CB Dj tail local bridge: CB B tail COLOR_OUT[0] -> EARLY_Z[0]
       * (with B.tail_att_local_avail_stages == 0) -> CB C EARLY_Z[0] -> FS */
      hk_render_pack_reset(&mid.render_pack);
      mid.render_pack.head_open = true;
      hk_render_pack_begin(&mid, &next_rp);
      mid.render_pack.tail_open = true;
      mid.render_pack.tail_pass = cmd_a.render_pack.tail_pass;
      hk_render_pack_note_barrier(&mid, &col_to_ez_dep);
      assert(mid.render_pack.tail_att_local_avail_stages == 0);
      assert(mid.render_pack.tail_chain.count == 1);
      mid.render_pack.tail = true;
      mid.render_pack.terminate = fake_term;

      hk_render_pack_reset(&tail_c.render_pack);
      tail_c.render_pack.head_open = true;
      hk_render_pack_note_barrier(&tail_c, &ez_to_fs_dep);
      hk_render_pack_begin(&tail_c, &next_rp);

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      assert(hk_render_pack_boundary(&r, &cmd_a, &mid, cs_mid, cs_a) == NULL);
      hk_render_pack_run_join(&r, &cmd_a, &mid, cs_mid);
      why = hk_render_pack_boundary(&r, &mid, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      /* (f) 3-CB Dj intra-CB local bridge: CB B intra-CB COLOR_OUT[0] ->
       * EARLY_Z[0] (with cs_mid->m5_att_local_avail_stages == 0) -> CB C
       * EARLY_Z[0] -> FS[SHADER_READ] */
      hk_render_pack_reset(&mid.render_pack);
      mid.render_pack.head_open = true;
      hk_render_pack_begin(&mid, &next_rp);
      mid.render_pack.tail = true;
      mid.render_pack.tail_pass = cmd_a.render_pack.tail_pass;
      mid.render_pack.terminate = fake_term;
      hk_pass_merge_chain_reset(&cs_mid->m5_chain);
      cs_mid->m5_att_local_avail_stages = 0;
      hk_pass_merge_chain_add(&cs_mid->m5_chain,
                              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
                              false);

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      assert(hk_render_pack_boundary(&r, &cmd_a, &mid, cs_mid, cs_a) == NULL);
      hk_render_pack_run_join(&r, &cmd_a, &mid, cs_mid);
      assert((r.att_local_avail_stages &
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT) != 0);
      why = hk_render_pack_boundary(&r, &mid, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));
      hk_pass_merge_chain_reset(&cs_mid->m5_chain);

      /* (g) 3-CB tail vis-chain bridge: CB B tail COLOR_OUT[0] ->
       * FS[SHADER_READ] -> CB C (no head barrier) MUST promote and refuse! */
      hk_render_pack_reset(&mid.render_pack);
      mid.render_pack.head_open = true;
      hk_render_pack_begin(&mid, &next_rp);
      mid.render_pack.tail_open = true;
      mid.render_pack.tail_pass = cmd_a.render_pack.tail_pass;
      hk_render_pack_note_barrier(&mid, &chain_dep);
      assert(mid.render_pack.tail_dep == HK_M5_MERGE_DEP_ORDERED);
      assert(!mid.render_pack.tail_att_available);
      assert(mid.render_pack.tail_att_not_visible);
      mid.render_pack.tail = true;
      mid.render_pack.terminate = fake_term;

      hk_render_pack_reset(&tail_c.render_pack);
      tail_c.render_pack.head_open = true;
      hk_render_pack_begin(&tail_c, &next_rp);

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      assert(hk_render_pack_boundary(&r, &cmd_a, &mid, cs_mid, cs_a) == NULL);
      hk_render_pack_run_join(&r, &cmd_a, &mid, cs_mid);
      why = hk_render_pack_boundary(&r, &mid, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      hk_cs_destroy(cs_mid);
      hk_cs_destroy(cs_tc);
      struct hk_cmd_buffer *extra_cbs[] = {&mid, &tail_c, &ts_cb};
      for (unsigned i = 0; i < ARRAY_SIZE(extra_cbs); ++i) {
         list_for_each_entry_safe(struct hk_cs, cs,
                                  &extra_cbs[i]->control_streams, node) {
            list_del(&cs->node);
            hk_cs_destroy(cs);
         }
         util_dynarray_fini(&extra_cbs[i]->sync_pass_records);
         util_dynarray_fini(&extra_cbs[i]->render_pack_undef_alias_va);
         util_dynarray_fini(&extra_cbs[i]->render_pack_undef_alias_images);
      }
   }

   struct hk_cmd_buffer *cbs[] = {&cmd, &cmd_a, &cmd_b, &cmd_c};
   for (unsigned i = 0; i < ARRAY_SIZE(cbs); ++i) {
      if (cbs[i]->m5_pushed_images)
         _mesa_set_destroy(cbs[i]->m5_pushed_images, NULL);
      list_for_each_entry_safe(struct hk_cs, cs, &cbs[i]->control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_fini(&cbs[i]->sync_pass_records);
      util_dynarray_fini(&cbs[i]->render_pack_undef_alias_va);
      util_dynarray_fini(&cbs[i]->render_pack_undef_alias_images);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
}

static void
test_disjoint_multi_clear_accumulation(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};

   /* 5 disjoint 3216x2080 placed ALIAS_BIT GBuffer RTs (SceneColor + GBufferA..D). */
   struct hk_image gbuf[5];
   struct hk_image_view gbuf_views[5];
   VkClearValue clear_vals[5];
   for (unsigned i = 0; i < 5; ++i) {
      gbuf[i] = make_clear_test_image(
         &local_mem, 0x10000000ULL + (uint64_t)i * 0x4000000ULL, 0x3000000ULL,
         3216, 2080, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
      gbuf_views[i] = make_clear_test_view(
         &gbuf[i], VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
      clear_vals[i] = (VkClearValue){
         .color = {.float32 = {0.1f * (float)(i + 1), 0.2f, 0.3f, 1.0f}},
      };
   }

   const VkMemoryBarrier2 tiler_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo tiler_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &tiler_bar,
   };

   /* 1. Five consecutive disjoint ClearRTV passes accumulate into
    * deferred_clear[0..4] across hk_flush_deferred_clears_for_render and
    * intervening tiler_renderpass_barriers, then ALL 5 absorb directly into
    * BasePass's LOAD_OP_CLEAR with 0 remaining standalone clear streams! */
   struct hk_cs *clear_cs[5];
   for (unsigned i = 0; i < 5; ++i) {
      VkRenderingAttachmentInfo clear_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&gbuf_views[i]),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = clear_vals[i],
      };
      VkRenderingInfo clear_rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.offset = {0, 0}, .extent = {3216, 2080}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &clear_att,
      };
      VkRenderingInfo copy;
      VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
      const VkRenderingInfo *taken = hk_take_deferred_clears(
         &cmd, &clear_rp, &copy, copy_col, &copy_z, &copy_s);
      assert(taken == &clear_rp);
      hk_flush_deferred_clears_for_render(&cmd, taken);
      assert(cmd.state.deferred_clear_count == i);

      clear_cs[i] = record_render(&cmd);
      clear_cs[i]->g17p_pass_ends = true;
      clear_cs[i]->cr.width = 3216;
      clear_cs[i]->cr.height = 2080;
      clear_cs[i]->tib.nr_samples = 1;
      if (i > 0)
         clear_cs[i]->sync.dep[HK_SYNC_VDM].cut = clear_cs[i - 1];
      cmd.current_cs.gfx = clear_cs[i];
      cmd.sync.pass_vdm = clear_cs[i];
      cmd.state.gfx.render = (struct hk_rendering_state){
         .area = {.offset = {0, 0}, .extent = {3216, 2080}},
         .layer_count = 1,
         .color_att_count = 1,
         .color_att[0] = {
            .iview = &gbuf_views[i],
            .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .clear = true,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      memcpy(cmd.state.gfx.render.color_att[0].clear_colour,
             clear_vals[i].color.uint32, sizeof(clear_vals[i].color.uint32));

      assert(!hk_optimize_empty_vdm(&cmd));
      cmd.current_cs.gfx = NULL;
      assert(cmd.state.deferred_clear_count == i + 1);
      assert(cmd.state.deferred_clear[i].vdm_cs == clear_cs[i]);

      assert(!hk_deferred_clear_barrier_flushes(&cmd, &tiler_dep));
      hk_deferred_clear_note_barrier(&cmd, &tiler_dep);
      assert(!cmd.state.deferred_clear[i].non_att_visible);
   }

   /* Verify BasePass (5 RTs LOAD_OP_LOAD) absorbs ALL 5 clears and drops all 5
    * empty VDM streams cleanly! */
   VkRenderingAttachmentInfo base_atts[5];
   for (unsigned i = 0; i < 5; ++i) {
      base_atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&gbuf_views[i]),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   VkRenderingInfo base_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layerCount = 1,
      .colorAttachmentCount = 5,
      .pColorAttachments = base_atts,
   };
   VkRenderingInfo base_copy;
   VkRenderingAttachmentInfo base_copy_col[HK_MAX_RTS], base_copy_z, base_copy_s;
   const VkRenderingInfo *taken = hk_take_deferred_clears(
      &cmd, &base_rp, &base_copy, base_copy_col, &base_copy_z, &base_copy_s);
   assert(taken == &base_copy);
   for (unsigned i = 0; i < 5; ++i) {
      assert(taken->pColorAttachments[i].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
      assert(taken->pColorAttachments[i].clearValue.color.float32[0] ==
             clear_vals[i].color.float32[0]);
   }
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* 2. Dropping an earlier deferred VDM (cs0) while cs1 remains deferred with
    * gfx_dep[VDM].cut == cs0 MUST update cs1's gfx_dep[VDM].cut cleanly (no
    * dangling pointer to recycled cs0). */
   struct hk_cs *cs0 = record_render(&cmd);
   cs0->g17p_pass_ends = true;
   cs0->cr.width = 3216;
   cs0->cr.height = 2080;
   cs0->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs0;
   cmd.sync.pass_vdm = cs0;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &gbuf_views[0],
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;

   struct hk_cs *cs1 = record_render(&cmd);
   cs1->g17p_pass_ends = true;
   cs1->cr.width = 3216;
   cs1->cr.height = 2080;
   cs1->tib.nr_samples = 1;
   cs1->sync.dep[HK_SYNC_VDM].cut = cs0;
   cmd.current_cs.gfx = cs1;
   cmd.sync.pass_vdm = cs1;
   cmd.state.gfx.render.color_att[0].iview = &gbuf_views[1];
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 2);
   assert(cmd.state.deferred_clear[1].gfx_dep[HK_SYNC_VDM].cut == cs0);

   /* Absorb only gbuf[0] -> drops cs0 and clears dangling cut on gbuf[1]. */
   VkRenderingInfo only0_rp = base_rp;
   only0_rp.colorAttachmentCount = 1;
   only0_rp.pColorAttachments = &base_atts[0];
   taken = hk_take_deferred_clears(&cmd, &only0_rp, &base_copy, base_copy_col,
                                   &base_copy_z, &base_copy_s);
   assert(taken == &base_copy);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].image == &gbuf[1]);
   assert(cmd.state.deferred_clear[0].gfx_dep[HK_SYNC_VDM].cut == NULL);

   /* 3. Mid-pass flush invariant: while sync.in_pass == true, flushing
    * deferred clears keeps vdm_cs in control_streams (zero CDM fills mid-pass). */
   cmd.sync.in_pass = true;
   hk_flush_deferred_clears(&cmd);
   cmd.sync.in_pass = false;
   assert(cmd.state.deferred_clear_count == 0);
   assert(!list_is_empty(&cmd.control_streams));
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == cs1);
   list_del(&cs1->node);
   hk_cs_destroy(cs1);
   hk_sync_reset(&cmd);

   /* 4. Disjoint ClearRTV(A) -> VkImageMemoryBarrier2(A: COLOR_W -> FS/SHADER_READ)
    * -> Render(B): MUST flush A BEFORE Render(B) (both ALIAS_BIT and non-ALIAS_BIT,
    * plus WAW barrier with dstAccessMask == 0)! */
   struct hk_image non_alias_a = make_clear_test_image(
      &local_mem, 0x50000000, 0x1000000, 512, 512,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1, 1);
   struct hk_image_view non_alias_a_view = make_clear_test_view(
      &non_alias_a, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   /* 4a: Non-ALIAS_BIT RAW barrier marks non_att_visible -> flushes on Render(B). */
   struct hk_cs *cs_a = record_render(&cmd);
   cs_a->g17p_pass_ends = true;
   cs_a->cr.width = 512;
   cs_a->cr.height = 512;
   cs_a->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs_a;
   cmd.sync.pass_vdm = cs_a;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {512, 512}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &non_alias_a_view,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);

   VkImageMemoryBarrier2 read_a_bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&non_alias_a),
   };
   const VkDependencyInfo read_a_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &read_a_bar,
   };
   assert(!hk_deferred_clear_barrier_flushes(&cmd, &read_a_dep));
   hk_deferred_clear_note_barrier(&cmd, &read_a_dep);
   assert(cmd.state.deferred_clear[0].non_att_visible);

   VkRenderingInfo render_b_rp = base_rp;
   render_b_rp.colorAttachmentCount = 1;
   render_b_rp.pColorAttachments = &base_atts[1];
   hk_flush_deferred_clears_for_render(&cmd, &render_b_rp);
   assert(cmd.state.deferred_clear_count == 0);
   assert(!list_is_empty(&cmd.control_streams));
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == cs_a);
   list_del(&cs_a->node);
   hk_cs_destroy(cs_a);
   hk_sync_reset(&cmd);

   /* 4b: ALIAS_BIT WAW barrier (dstStage=FS, dstAccess=0) marks non_att_visible
    * and flushes BEFORE disjoint Render(B). */
   struct hk_cs *cs_waw = record_render(&cmd);
   cs_waw->g17p_pass_ends = true;
   cs_waw->cr.width = 3216;
   cs_waw->cr.height = 2080;
   cs_waw->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs_waw;
   cmd.sync.pass_vdm = cs_waw;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &gbuf_views[0],
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;

   VkImageMemoryBarrier2 waw_bar = read_a_bar;
   waw_bar.image = hk_image_to_handle(&gbuf[0]);
   waw_bar.dstAccessMask = 0;
   waw_bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   waw_bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
   const VkDependencyInfo waw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &waw_bar,
   };
   hk_deferred_clear_note_barrier(&cmd, &waw_dep);
   assert(cmd.state.deferred_clear[0].non_att_visible);
   hk_flush_deferred_clears_for_render(&cmd, &render_b_rp);
   assert(cmd.state.deferred_clear_count == 0);
   list_del(&cs_waw->node);
   hk_cs_destroy(cs_waw);
   hk_sync_reset(&cmd);

   /* 5. Overlapping VA alias between ClearRTV(A) and Render(B) MUST flush A
    * BEFORE Render(B) (zero alias race)! */
   struct hk_image alias_of_0 = make_clear_test_image(
      &local_mem, 0x11000000ULL, 0x1000000ULL, 1024, 1024,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view alias_of_0_view = make_clear_test_view(
      &alias_of_0, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   struct hk_cs *cs_alias = record_render(&cmd);
   cs_alias->g17p_pass_ends = true;
   cs_alias->cr.width = 3216;
   cs_alias->cr.height = 2080;
   cs_alias->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs_alias;
   cmd.sync.pass_vdm = cs_alias;
   cmd.state.gfx.render.color_att[0].iview = &gbuf_views[0];
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);

   VkRenderingAttachmentInfo alias_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&alias_of_0_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo alias_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {1024, 1024}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &alias_att,
   };
   hk_flush_deferred_clears_for_render(&cmd, &alias_rp);
   assert(cmd.state.deferred_clear_count == 0);
   assert(!list_is_empty(&cmd.control_streams));
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == cs_alias);
   list_del(&cs_alias->node);
   hk_cs_destroy(cs_alias);
   hk_sync_reset(&cmd);

   /* 6. Two images X and Z sharing overlapping VkDeviceMemory WITHOUT
    * VK_IMAGE_CREATE_ALIAS_BIT (legal transient render-graph aliasing):
    *   Case A: ClearRTV(X) -> Render(Z) MUST flush X BEFORE Render(Z) (never
    *     reordered after Z), and a barrier on Z marks X non_att_visible.
    *   Case B: ClearRTV(X) -> ClearRTV(Z) MUST NOT overlap in one
    *     AGX_BARRIER_OVERLAP CDM stream without a barrier. */
   struct hk_image non_alias_x = make_clear_test_image(
      &local_mem, 0x60000000ULL, 0x1000000ULL, 512, 512,
      VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   struct hk_image_view non_alias_x_view = make_clear_test_view(
      &non_alias_x, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_image non_alias_z = make_clear_test_image(
      &local_mem, 0x60800000ULL, 0x1000000ULL, 512, 512,
      VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   struct hk_image_view non_alias_z_view = make_clear_test_view(
      &non_alias_z, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   /* Case A: ClearRTV(X) -> Render(Z) flushes X before Render(Z). */
   struct hk_cs *cs_x = record_render(&cmd);
   cs_x->g17p_pass_ends = true;
   cs_x->cr.width = 512;
   cs_x->cr.height = 512;
   cs_x->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs_x;
   cmd.sync.pass_vdm = cs_x;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {512, 512}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &non_alias_x_view,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);

   /* Barrier on non-ALIAS overlapping Z must mark X non_att_visible. */
   VkImageMemoryBarrier2 bar_z = read_a_bar;
   bar_z.image = hk_image_to_handle(&non_alias_z);
   const VkDependencyInfo dep_z = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar_z,
   };
   assert(hk_deferred_clear_note_barrier(&cmd, &dep_z));
   assert(cmd.state.deferred_clear[0].non_att_visible);
   cmd.state.deferred_clear[0].non_att_visible = false;

   /* Even without a barrier, Render(Z) must detect VA overlap and flush X! */
   VkRenderingAttachmentInfo z_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&non_alias_z_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo z_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {512, 512}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &z_att,
   };
   hk_flush_deferred_clears_for_render(&cmd, &z_rp);
   assert(cmd.state.deferred_clear_count == 0);
   assert(!list_is_empty(&cmd.control_streams));
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == cs_x);
   list_del(&cs_x->node);
   hk_cs_destroy(cs_x);
   hk_sync_reset(&cmd);

   /* Case B1: ClearRTV(X) -> ClearRTV(Z) via render pass flushes X before Z. */
   struct hk_cs *cs_x2 = record_render(&cmd);
   cs_x2->g17p_pass_ends = true;
   cs_x2->cr.width = 512;
   cs_x2->cr.height = 512;
   cs_x2->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs_x2;
   cmd.sync.pass_vdm = cs_x2;
   cmd.state.gfx.render.color_att[0].iview = &non_alias_x_view;
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);

   VkRenderingAttachmentInfo clear_z_att = z_att;
   clear_z_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   VkRenderingInfo clear_z_rp = z_rp;
   clear_z_rp.pColorAttachments = &clear_z_att;
   hk_flush_deferred_clears_for_render(&cmd, &clear_z_rp);
   assert(cmd.state.deferred_clear_count == 0);
   assert(!list_is_empty(&cmd.control_streams));
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == cs_x2);
   list_del(&cs_x2->node);
   hk_cs_destroy(cs_x2);
   hk_sync_reset(&cmd);

   /* Case B2: Defense-in-depth CDM batch overlap check: flushing two from_gfx
    * deferred clears on non-ALIAS overlapping X and Z MUST split into 2
    * separate CDM streams (never batched into one AGX_BARRIER_OVERLAP CDM). */
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &non_alias_x,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .from_gfx = true,
   };
   cmd.state.deferred_clear[1] = (struct hk_deferred_clear){
      .image = &non_alias_z,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .from_gfx = true,
   };
   cmd.state.deferred_clear_count = 2;
   hk_flush_deferred_clears(&cmd);
   assert(cmd.state.deferred_clear_count == 0);
   unsigned cdm_count = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd.control_streams, node) {
      if (cs->type == HK_CS_CDM) {
         assert(cs->stats.cmds == 1);
         cdm_count++;
      }
   }
   assert(cdm_count == 2);

   /* Case B3: hk_defer_clear(X) -> hk_defer_clear(Z) (non-ALIAS overlapping)
    * flushes X before deferring Z. */
   const VkImageSubresourceRange full_color_range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   assert(hk_defer_clear(&cmd, &non_alias_x, VK_IMAGE_ASPECT_COLOR_BIT,
                         &clear_vals[0], 1, &full_color_range));
   assert(cmd.state.deferred_clear_count == 1);
   assert(hk_defer_clear(&cmd, &non_alias_z, VK_IMAGE_ASPECT_COLOR_BIT,
                         &clear_vals[1], 1, &full_color_range));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].image == &non_alias_z);
   hk_flush_deferred_clears(&cmd);
   assert(cmd.state.deferred_clear_count == 0);

   /* 8. Blocker 3a: Deferred clear on non-ALIAS_BIT image marked
    * non_att_visible (e.g. via VkMemoryBarrier2 COLOR_OUT[COL_W] ->
    * VERTEX_SHADER[SHADER_READ]) followed by a pass binding that image in
    * COLOR_ATTACHMENT_OPTIMAL (LOAD_OP_LOAD or LOAD_OP_CLEAR) MUST NOT drop
    * the kept VDM clear before DRAM (an aliasing VkBuffer on the same
    * VkDeviceMemory may read it in the next pass). */
   {
      list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      hk_sync_reset(&cmd);

      struct hk_cs *cs_nv = record_render(&cmd);
      cs_nv->g17p_pass_ends = true;
      cs_nv->cr.width = 512;
      cs_nv->cr.height = 512;
      cs_nv->tib.nr_samples = 1;
      cmd.current_cs.gfx = cs_nv;
      cmd.sync.pass_vdm = cs_nv;
      cmd.state.gfx.render = (struct hk_rendering_state){
         .area = {.offset = {0, 0}, .extent = {512, 512}},
         .layer_count = 1,
         .color_att_count = 1,
         .color_att[0] = {
            .iview = &non_alias_a_view,
            .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .clear = true,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      assert(!hk_optimize_empty_vdm(&cmd));
      cmd.current_cs.gfx = NULL;
      assert(cmd.state.deferred_clear_count == 1);
      assert(cmd.state.deferred_clear[0].vdm_cs == cs_nv);

      const VkMemoryBarrier2 vs_read_bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo vs_read_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &vs_read_bar,
      };
      assert(!hk_deferred_clear_barrier_flushes(&cmd, &vs_read_dep));
      assert(hk_deferred_clear_note_barrier(&cmd, &vs_read_dep));
      assert(cmd.state.deferred_clear[0].non_att_visible);

      /* Next pass binds non_alias_a in COLOR_ATTACHMENT_OPTIMAL with
       * LOAD_OP_LOAD: hk_take_deferred_clears MUST require fill (keep entry &
       * vdm_cs in control_streams), and hk_flush_deferred_clears_for_render
       * commits cs_nv to DRAM before the pass. */
      VkRenderingAttachmentInfo na_load_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&non_alias_a_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo na_load_rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.offset = {0, 0}, .extent = {512, 512}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &na_load_att,
      };
      VkRenderingInfo nv_copy;
      VkRenderingAttachmentInfo nv_col[HK_MAX_RTS], nv_z, nv_s;
      const VkRenderingInfo *nv_taken = hk_take_deferred_clears(
         &cmd, &na_load_rp, &nv_copy, nv_col, &nv_z, &nv_s);
      assert(nv_taken == &nv_copy);
      assert(nv_taken->pColorAttachments[0].loadOp ==
             VK_ATTACHMENT_LOAD_OP_CLEAR);
      /* Entry MUST remain pending (fill=true) and cs_nv MUST NOT be dropped! */
      assert(cmd.state.deferred_clear_count == 1);
      assert(cmd.state.deferred_clear[0].vdm_cs == cs_nv);
      assert(!list_is_empty(&cmd.control_streams));
      assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) ==
             cs_nv);

      /* Same with LOAD_OP_CLEAR: MUST NOT overwrite/drop the visible clear! */
      VkRenderingAttachmentInfo na_clr_att = na_load_att;
      na_clr_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      VkRenderingInfo na_clr_rp = na_load_rp;
      na_clr_rp.pColorAttachments = &na_clr_att;
      assert(hk_take_deferred_clears(&cmd, &na_clr_rp, &nv_copy, nv_col, &nv_z,
                                     &nv_s) == &na_clr_rp);
      assert(cmd.state.deferred_clear_count == 1);
      assert(cmd.state.deferred_clear[0].vdm_cs == cs_nv);

      /* Also verify the clear-only VDM pass-merge gate refuses an exposed
       * (non_att_visible) clear so hk_CmdBeginRendering() cannot bypass it. */
      assert(hk_deferred_clears_owned_by_vdm(&cmd, cs_nv));
      assert(!hk_deferred_clears_owned_by_vdm_unexposed(&cmd, cs_nv));

      hk_flush_deferred_clears_for_render(&cmd, &na_load_rp);
      assert(cmd.state.deferred_clear_count == 0);
      assert(!list_is_empty(&cmd.control_streams));
      assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) ==
             cs_nv);
      list_del(&cs_nv->node);
      hk_cs_destroy(cs_nv);
      hk_sync_reset(&cmd);
   }

   /* 9. Blocker 3b: VkBufferMemoryBarrier2 uses exact buffer-to-image VA
    * overlap (without requiring VK_IMAGE_CREATE_ALIAS_BIT), failing closed on
    * sparse/unbound buffers, while a non-overlapping buffer on the same
    * VkDeviceMemory does NOT falsely flush or mark non_att_visible. */
   {
      struct hk_cs *cs_buf = record_render(&cmd);
      cs_buf->g17p_pass_ends = true;
      cs_buf->cr.width = 512;
      cs_buf->cr.height = 512;
      cs_buf->tib.nr_samples = 1;
      cmd.current_cs.gfx = cs_buf;
      cmd.sync.pass_vdm = cs_buf;
      cmd.state.gfx.render = (struct hk_rendering_state){
         .area = {.offset = {0, 0}, .extent = {512, 512}},
         .layer_count = 1,
         .color_att_count = 1,
         .color_att[0] = {
            .iview = &non_alias_a_view,
            .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .clear = true,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      assert(!hk_optimize_empty_vdm(&cmd));
      cmd.current_cs.gfx = NULL;
      assert(cmd.state.deferred_clear_count == 1);

      /* non_alias_a occupies [0x50000000, 0x51000000). */
      struct hk_buffer buf_disjoint = {0};
      buf_disjoint.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf_disjoint.vk.device_address = 0x51000000ULL;
      buf_disjoint.vk.size = 0x100000ULL;

      struct hk_buffer buf_overlap = {0};
      buf_overlap.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf_overlap.vk.device_address = 0x50800000ULL;
      buf_overlap.vk.size = 0x100000ULL;

      struct hk_buffer buf_unbound = {0};
      buf_unbound.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf_unbound.vk.device_address = 0;
      buf_unbound.vk.size = 0x100000ULL;

      /* Non-overlapping buffer on same memory: MUST NOT flush or mark! */
      VkBufferMemoryBarrier2 b_disj = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .buffer = hk_buffer_to_handle(&buf_disjoint),
         .offset = 0,
         .size = VK_WHOLE_SIZE,
      };
      const VkDependencyInfo dep_disj = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &b_disj,
      };
      assert(!hk_deferred_clear_barrier_flushes(&cmd, &dep_disj));
      assert(!hk_deferred_clear_note_barrier(&cmd, &dep_disj));
      assert(!cmd.state.deferred_clear[0].non_att_visible);

      /* Overlapping buffer on non-ALIAS_BIT image: MUST flush AND mark! */
      VkBufferMemoryBarrier2 b_ov = b_disj;
      b_ov.buffer = hk_buffer_to_handle(&buf_overlap);
      const VkDependencyInfo dep_ov = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &b_ov,
      };
      assert(hk_deferred_clear_barrier_flushes(&cmd, &dep_ov));
      assert(hk_deferred_clear_note_barrier(&cmd, &dep_ov));
      assert(cmd.state.deferred_clear[0].non_att_visible);
      cmd.state.deferred_clear[0].non_att_visible = false;

      /* Overlapping buffer WAW barrier (dstAccessMask == 0): doesn't immediate-
       * flush, DOES mark non_att_visible so next pass commits to DRAM! */
      VkBufferMemoryBarrier2 b_ov_waw = b_ov;
      b_ov_waw.dstAccessMask = 0;
      const VkDependencyInfo dep_ov_waw = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &b_ov_waw,
      };
      assert(!hk_deferred_clear_barrier_flushes(&cmd, &dep_ov_waw));
      assert(hk_deferred_clear_note_barrier(&cmd, &dep_ov_waw));
      assert(cmd.state.deferred_clear[0].non_att_visible);
      cmd.state.deferred_clear[0].non_att_visible = false;

      /* Unbound buffer (device_address == 0): MUST fail closed! */
      VkBufferMemoryBarrier2 b_unk = b_disj;
      b_unk.buffer = hk_buffer_to_handle(&buf_unbound);
      const VkDependencyInfo dep_unk = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &b_unk,
      };
      assert(hk_deferred_clear_barrier_flushes(&cmd, &dep_unk));
      assert(hk_deferred_clear_note_barrier(&cmd, &dep_unk));

      cmd.state.deferred_clear_count = 0;
      list_del(&cs_buf->node);
      hk_cs_destroy(cs_buf);
      hk_sync_reset(&cmd);
   }

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_lazy_general_deferred_clear_vdm(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};

   /* Non-aliased tracked optimal D32S8 image and RGBA8 color image. */
   struct hk_image zs_img = make_clear_test_image(
      &local_mem, 0x20000000ULL, 0x2000000ULL, 2408, 1506,
      VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      0, 1, 1);
   zs_img.plane_count = 2;
   zs_img.planes[1].mem = &local_mem;
   zs_img.planes[1].addr = 0x22000000ULL;
   zs_img.planes[1].layout.size_B = 0x400000ULL;
   zs_img.va_bind_tracked = true;
   zs_img.has_va_alias = 0;

   struct hk_image_view z_view = make_clear_test_view(
      &zs_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0);
   struct hk_image_view s_view = make_clear_test_view(
      &zs_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0);

   struct hk_image rt_img = make_clear_test_image(
      &local_mem, 0x30000000ULL, 0x2000000ULL, 2408, 1506,
      VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   rt_img.va_bind_tracked = true;
   rt_img.has_va_alias = 0;
   struct hk_image_view rt_view = make_clear_test_view(
      &rt_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   const uint64_t zs_bloom = hk_image_att_bloom(&zs_img.vk);
   assert(zs_bloom != 0 && zs_bloom != UINT64_MAX);

   /* 1. Positive: kept clear-only VDM under GENERAL + non_att_visible=true is
    * removed from deferred_clear[] and handed to lazy_out while VDM stays live
    * in control_streams until EndRendering. */
   {
      hk_sync_reset(&cmd);
      struct hk_cs *vdm = record_render(&cmd);

      cmd.state.deferred_clear_count = 1;
      cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
         .image = &zs_img,
         .aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .value = {.depthStencil = {.depth = 1.0f, .stencil = 7}},
         .from_gfx = true,
         .non_att_visible = true,
         .vdm_cs = vdm,
      };

      VkRenderingAttachmentInfo z_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&z_view),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingAttachmentInfo s_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&s_view),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.offset = {0, 0}, .extent = {2408, 1506}},
         .layerCount = 1,
         .pDepthAttachment = &z_att,
         .pStencilAttachment = &s_att,
      };
      VkRenderingInfo copy;
      VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
      struct hk_lazy_clear_vdm_list lazy;
      const VkRenderingInfo *taken = hk_take_deferred_clears_ex(
         &cmd, &rp, &copy, copy_col, &copy_z, &copy_s, &lazy);
      assert(taken == &copy);
      assert(copy.pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
      assert(copy.pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
      assert(copy.pDepthAttachment->clearValue.depthStencil.depth == 1.0f);
      assert(copy.pStencilAttachment->clearValue.depthStencil.stencil == 7);
      assert(cmd.state.deferred_clear_count == 0);
      assert(lazy.count == 1 && lazy.vdms[0] == vdm);
      assert(lazy.bloom == zs_bloom);
      assert(lazy.zls_store_aspects ==
             (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
      assert(lazy.any_store);
      assert(list_length(&cmd.control_streams) == 1);

      /* 2. LOAD_OP_CLEAR overwrite under GENERAL preserves Pass 2 clear value
       * and queues VDM for lazy drop. */
      cmd.state.deferred_clear_count = 1;
      cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
         .image = &zs_img,
         .aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .value = {.depthStencil = {.depth = 1.0f, .stencil = 7}},
         .from_gfx = true,
         .non_att_visible = true,
         .vdm_cs = vdm,
      };
      z_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      z_att.clearValue.depthStencil.depth = 0.25f;
      s_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      s_att.clearValue.depthStencil.stencil = 3;
      taken = hk_take_deferred_clears_ex(&cmd, &rp, &copy, copy_col, &copy_z,
                                         &copy_s, &lazy);
      assert(taken == &copy);
      assert(copy.pDepthAttachment->clearValue.depthStencil.depth == 0.25f);
      assert(copy.pStencilAttachment->clearValue.depthStencil.stencil == 3);
      assert(cmd.state.deferred_clear_count == 0);
      assert(lazy.count == 1 && lazy.vdms[0] == vdm);

      /* 3. Negative: ALIAS_BIT, has_va_alias, untracked, feedback-loop layout,
       * feedback flags, suspending pass, and timestamped VDM all stay DC_KEEP. */
      z_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      s_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      for (unsigned neg = 0; neg < 7; ++neg) {
         zs_img.vk.create_flags = (neg == 0) ? VK_IMAGE_CREATE_ALIAS_BIT : 0;
         zs_img.has_va_alias = (neg == 1) ? 1u : 0u;
         zs_img.va_bind_tracked = (neg != 2);
         z_att.imageLayout =
            (neg == 3) ? VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
                       : VK_IMAGE_LAYOUT_GENERAL;
         VkRenderingAttachmentFlagsInfoKHR fb_flags = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
            .flags = VK_ATTACHMENT_DESCRIPTION_MAY_ALIAS_BIT,
         };
         z_att.pNext = (neg == 4) ? &fb_flags : NULL;
         rp.flags = (neg == 5) ? VK_RENDERING_SUSPENDING_BIT : 0;
         vdm->timestamp.end.handle = (neg == 6) ? 1u : 0u;

         cmd.state.deferred_clear_count = 1;
         cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
            .image = &zs_img,
            .aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
            .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
            .value = {.depthStencil = {.depth = 1.0f, .stencil = 7}},
            .from_gfx = true,
            .non_att_visible = true,
            .vdm_cs = vdm,
         };
         taken = hk_take_deferred_clears_ex(&cmd, &rp, &copy, copy_col, &copy_z,
                                            &copy_s, &lazy);
         assert(taken == &copy);
         assert(lazy.count == 0);
         assert(cmd.state.deferred_clear_count == 1);
      }
      zs_img.vk.create_flags = 0;
      zs_img.has_va_alias = 0;
      zs_img.va_bind_tracked = true;
      z_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
      z_att.pNext = NULL;
      rp.flags = 0;
      vdm->timestamp.end.handle = 0;

      /* 3b. Positive: secondary-CB primary passes take lazy VDM clears too. */
      rp.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
      cmd.state.deferred_clear_count = 1;
      cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
         .image = &zs_img,
         .aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .value = {.depthStencil = {.depth = 1.0f, .stencil = 7}},
         .from_gfx = true,
         .non_att_visible = true,
         .vdm_cs = vdm,
      };
      taken = hk_take_deferred_clears_ex(&cmd, &rp, &copy, copy_col, &copy_z,
                                         &copy_s, &lazy);
      assert(taken == &copy);
      assert(lazy.count == 1 && lazy.vdms[0] == vdm);
      assert(cmd.state.deferred_clear_count == 0);
      rp.flags = 0;

      /* 4. Negative: sibling entry sharing the same vdm_cs not absorbed by
       * Pass 2 demotes the lazy entry back to DC_KEEP. */
      cmd.state.deferred_clear_count = 2;
      cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
         .image = &zs_img,
         .aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .value = {.depthStencil = {.depth = 1.0f, .stencil = 7}},
         .from_gfx = true,
         .non_att_visible = true,
         .vdm_cs = vdm,
      };
      cmd.state.deferred_clear[1] = (struct hk_deferred_clear){
         .image = &rt_img,
         .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .from_gfx = true,
         .vdm_cs = vdm,
      };
      taken = hk_take_deferred_clears_ex(&cmd, &rp, &copy, copy_col, &copy_z,
                                         &copy_s, &lazy);
      assert(taken == &copy);
      assert(lazy.count == 0);
      assert(cmd.state.deferred_clear_count == 2);

      /* 5. Shared vdm_cs where RT0 is DC_DROP_NOW (strict COLOR_ATTACHMENT)
       * and Z/S is DC_LAZY (GENERAL): VDM must NOT be dropped eagerly; stays
       * alive in lazy_out with combined store flags. */
      VkRenderingAttachmentInfo rt_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      rp.colorAttachmentCount = 1;
      rp.pColorAttachments = &rt_att;
      z_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      s_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      taken = hk_take_deferred_clears_ex(&cmd, &rp, &copy, copy_col, &copy_z,
                                         &copy_s, &lazy);
      assert(taken == &copy);
      assert(cmd.state.deferred_clear_count == 0);
      assert(lazy.count == 1 && lazy.vdms[0] == vdm);
      assert(lazy.any_store);
      assert(list_length(&cmd.control_streams) == 1);

      list_del(&vdm->node);
      hk_cs_destroy(vdm);
   }

   /* 6. hk_sync_forget_stream() preserves transitive cross-engine deps
    * (CDM -> V1 -> V2 and st->req[HK_SYNC_GFX]) when V1 is forgotten. */
   {
      hk_sync_reset(&cmd);
      struct hk_cs *cdm = hk_cs_create(&cmd, true);
      assert(cdm);
      list_addtail(&cdm->node, &cmd.control_streams);
      hk_sync_stream_created(&cmd, cdm, &cmd.current_cs.cs, true);
      cmd.current_cs.cs = NULL;
      hk_sync_barrier(&cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);

      struct hk_cs *v1 = record_render(&cmd);
      assert(v1->sync.dep[HK_SYNC_CDM].cut == cdm);

      hk_sync_barrier(&cmd, HK_SYNC_GFX, HK_SYNC_ALL);

      struct hk_cs *v2 = record_render(&cmd);
      hk_sync_vertex_exec(&cmd, v2);
      assert(v2->sync.dep[HK_SYNC_VDM].cut == v1);
      assert(v2->sync.dep_ta[HK_SYNC_VDM].cut == v1);
      v2->sync.dep[HK_SYNC_CDM].cut = NULL;
      v2->sync.dep_ta[HK_SYNC_CDM].cut = NULL;

      /* Also test a pending barrier in st->req pointing to v1. */
      const unsigned compute_idx = util_logbase2(HK_SYNC_COMPUTE);
      hk_sync_barrier(&cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
      cmd.sync.req[compute_idx][HK_SYNC_VDM].cut = v1;
      cmd.sync.req[compute_idx][HK_SYNC_CDM].cut = NULL;

      /* Forgetting v1 alone must propagate v1->sync.dep[CDM] transitively
       * into v2->sync.dep, v2->sync.dep_ta, and st->req. */
      hk_sync_forget_stream(&cmd, v1);
      list_del(&v1->node);
      hk_cs_destroy(v1);

      assert(v2->sync.dep[HK_SYNC_VDM].cut == NULL);
      assert(v2->sync.dep[HK_SYNC_CDM].cut == cdm);
      assert(v2->sync.dep_ta[HK_SYNC_VDM].cut == NULL);
      assert(v2->sync.dep_ta[HK_SYNC_CDM].cut == cdm);
      assert(cmd.sync.req[compute_idx][HK_SYNC_VDM].cut == NULL);
      assert(cmd.sync.req[compute_idx][HK_SYNC_CDM].cut == cdm);

      list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
   }

   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

/* A compressed copy of make_clear_test_image()'s layout. */
static void
compress_clear_test_image(struct hk_image *img)
{
   for (unsigned p = 0; p < img->plane_count; ++p) {
      struct ail_layout *layout = &img->planes[p].layout;
      layout->compressed = true;
      layout->width_px = img->vk.extent.width;
      layout->height_px = img->vk.extent.height;
      layout->depth_px = 1;
      layout->levels = img->vk.mip_levels;
      layout->metadata_offset_B = layout->size_B / 2;
      layout->compression_layer_stride_B = 0x10000;
      for (unsigned l = 0; l < img->vk.mip_levels; ++l) {
         layout->tilesize_el[l] = (struct ail_tile){64, 64};
         layout->level_offsets_B[l] = l * 0x1000;
      }
      layout->level_offsets_B[img->vk.mip_levels] = 0x100000;
   }
}

/* On HAL300 chips a compute job that writes compression metadata leaves texture
 * reads with the old copy (agx_chip_raw_metadata_writes_stale()). A render pass
 * that only clears a compressed attachment has to stay a render there, whatever
 * comes after it: also the end of the command buffer, or compute work.
 */
static void
test_compressed_clear_pass_stays_render(enum agx_chip chip)
{
   const bool stale = agx_chip_raw_metadata_writes_stale(chip);
   assert(stale == (chip != AGX_CHIP_G17P));

   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = chip;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory mem = {0};
   struct hk_image z_img = make_clear_test_image(
      &mem, 0x10000000ULL, 0x200000ULL, 256, 256, VK_FORMAT_D32_SFLOAT,
      VK_IMAGE_ASPECT_DEPTH_BIT,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      0, 6, 1);
   struct hk_image plain_z_img = z_img;
   plain_z_img.planes[0].addr = 0x20000000ULL;
   compress_clear_test_image(&z_img);
   struct hk_image rt_img = make_clear_test_image(
      &mem, 0x30000000ULL, 0x200000ULL, 256, 256,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1, 1);
   struct hk_image_view rt_view = make_clear_test_view(
      &rt_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   enum clear_case {
      CLEAR_COMPRESSED,
      CLEAR_UNCOMPRESSED,
      /* The levels below 16 pixels have no metadata. */
      CLEAR_SMALL_LEVEL,
      /* One render that clears an uncompressed colour target as well. */
      CLEAR_WITH_COLOR,
      /* The pass goes on in another stream. */
      CLEAR_THEN_CONTINUE,
      CLEAR_NOT_STORED,
      CLEAR_COMPUTE_FOLLOWS,
      CLEAR_TAKEN_BY_NEXT_PASS,
      CLEAR_CASES,
   };

   for (enum clear_case c = 0; c < CLEAR_CASES; ++c) {
      if (!stale && (c == CLEAR_THEN_CONTINUE || c == CLEAR_NOT_STORED))
         continue;

      hk_sync_reset(&cmd);
      cmd.current_cs.cs = NULL;
      const unsigned level = c == CLEAR_SMALL_LEVEL ? 5 : 0;
      const uint32_t size = 256 >> level;
      struct hk_image_view z_view = make_clear_test_view(
         c == CLEAR_UNCOMPRESSED ? &plain_z_img : &z_img, VK_IMAGE_VIEW_TYPE_2D,
         VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT, level, 0);
      const bool stored = c != CLEAR_NOT_STORED;

      struct hk_cs *clear = record_render(&cmd);
      clear->g17p_pass_ends = c != CLEAR_THEN_CONTINUE;
      clear->cr.process_empty_tiles = stored;
      clear->cr.width = clear->cr.height = size;
      clear->tib.nr_samples = 1;
      cmd.current_cs.gfx = clear;
      cmd.sync.pass_vdm = clear;
      cmd.state.gfx.render = (struct hk_rendering_state){
         .area = {.extent = {size, size}},
         .layer_count = 1,
         .color_att_count = c == CLEAR_WITH_COLOR,
         .color_att[0] = {
            .iview = &rt_view,
            .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .clear = true,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
         .depth_att = {
            .iview = &z_view,
            .vk_format = VK_FORMAT_D32_SFLOAT,
            .clear = true,
            .store_op = stored ? VK_ATTACHMENT_STORE_OP_STORE
                               : VK_ATTACHMENT_STORE_OP_DONT_CARE,
         },
         .unstored_clears = stored ? 0 : VK_IMAGE_ASPECT_DEPTH_BIT,
      };

      fill_count = fast_clear_count = 0;
      const bool replaced = hk_optimize_empty_vdm(&cmd);
      cmd.current_cs.gfx = NULL;
      assert(replaced == !stored);
      /* Only the last stream of a pass can wait for a pass that takes it. */
      assert(cmd.state.deferred_clear_count ==
             (!stored || c == CLEAR_THEN_CONTINUE ? 0
              : c == CLEAR_WITH_COLOR             ? 2
                                                  : 1));

      if (c == CLEAR_TAKEN_BY_NEXT_PASS) {
         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&z_view),
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {.extent = {size, size}},
            .layerCount = 1,
            .pDepthAttachment = &att,
         };
         VkRenderingInfo copy;
         VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
         const VkRenderingInfo *taken = hk_take_deferred_clears(
            &cmd, &info, &copy, copy_col, &copy_z, &copy_s);
         assert(taken == &copy);
         assert(taken->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
         assert(cmd.state.deferred_clear_count == 0);
         assert(list_is_empty(&cmd.control_streams));
         assert(fill_count + fast_clear_count == 0);
         continue;
      }

      /* Later work waits for the clear, however it is done. */
      hk_sync_barrier(&cmd, HK_SYNC_GFX, HK_SYNC_ALL);
      struct hk_cs *after = NULL;
      if (c == CLEAR_COMPUTE_FOLLOWS) {
         after = hk_cmd_buffer_get_cs(&cmd, true);
         assert(after);
      } else {
         hk_flush_deferred_clears(&cmd); /* as vkEndCommandBuffer() does */
      }
      assert(cmd.state.deferred_clear_count == 0);
      assert(!vk_command_buffer_has_error(&cmd.vk));

      const bool compressed = c != CLEAR_UNCOMPRESSED && c != CLEAR_SMALL_LEVEL;
      if (!stored) {
         assert(list_is_empty(&cmd.control_streams));
         assert(fill_count + fast_clear_count == 0);
      } else if (stale && compressed) {
         assert(fill_count + fast_clear_count == 0);
         assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) ==
                clear);
         assert(clear->type == HK_CS_VDM);
         assert(clear->cr.process_empty_tiles);
         assert(clear->scissor.size && clear->depth_bias.size);
         if (after)
            assert(after->sync.dep[HK_SYNC_VDM].cut == clear);
      } else {
         assert(fast_clear_count == compressed);
         assert(fill_count == (!compressed || c == CLEAR_WITH_COLOR));
         list_for_each_entry(struct hk_cs, cs, &cmd.control_streams, node)
            assert(cs->type == HK_CS_CDM);
      }

      list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
   }

   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_pending_z_store_hold_buffer_hardening(void)
{
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G17P;
   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);

   struct hk_cs prev_cs = {0};
   struct hk_device_memory z_mem = {0};
   struct hk_image z_img = {0};
   z_img.vk.image_type = VK_IMAGE_TYPE_2D;
   z_img.vk.extent = (VkExtent3D){64, 64, 1};
   z_img.vk.array_layers = z_img.vk.mip_levels = 1;
   z_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   z_img.plane_count = 1;
   z_img.planes[0].mem = &z_mem;
   z_img.planes[0].addr = 0x40000000ULL;
   z_img.planes[0].layout.size_B = 0x10000ULL;

   /* 1. Disjoint buffer range preserves pending_z_store and arms hold;
    * zero-size range also preserves pending_z_store. */
   cmd.state.pending_z_store.cs = &prev_cs;
   cmd.state.pending_z_store.image = &z_img;
   cmd.state.pending_z_store.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
   cmd.state.deferred_clear_hold = false;
   hk_deferred_clears_hold_buffer(&cmd, 0x40010000ULL, 0x4000ULL);
   assert(cmd.state.pending_z_store.cs == &prev_cs);
   assert(cmd.state.deferred_clear_hold);

   hk_deferred_clears_hold_buffer(&cmd, 0, 0);
   assert(cmd.state.pending_z_store.cs == &prev_cs);
   assert(cmd.state.deferred_clear_hold);

   /* 2. A subsequent overlapping range drops pending_z_store AND clears
    * deferred_clear_hold when no deferred clears remain. */
   hk_deferred_clears_hold_buffer(&cmd, 0x40008000ULL, 0x1000ULL);
   assert(cmd.state.pending_z_store.cs == NULL);
   assert(!cmd.state.deferred_clear_hold);

   /* 3. Zero address and wrapping [addr, addr + size) fail closed. */
   const struct {
      uint64_t addr;
      uint64_t size;
   } bad_ranges[] = {
      {0, 64},
      {UINT64_MAX - 32, 64},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_ranges); ++i) {
      cmd.state.pending_z_store.cs = &prev_cs;
      cmd.state.pending_z_store.image = &z_img;
      cmd.state.deferred_clear_hold = false;
      hk_deferred_clears_hold_buffer(&cmd, bad_ranges[i].addr,
                                     bad_ranges[i].size);
      assert(cmd.state.pending_z_store.cs == NULL);
      assert(!cmd.state.deferred_clear_hold);
   }

   /* 4. Unknown / external / sparse depth images fail closed even for a
    * disjoint buffer VA. */
   for (unsigned mode = 0; mode < 5; ++mode) {
      struct hk_device_memory m = {0};
      struct hk_image img = z_img;
      img.planes[0].mem = &m;
      if (mode == 0)
         img.planes[0].mem = NULL;
      else if (mode == 1)
         m.alias_import = true;
      else if (mode == 2)
         m.alias_fd = true;
      else if (mode == 3)
         m.vk.export_handle_types =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
      else
         img.vk.create_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;

      cmd.state.pending_z_store.cs = &prev_cs;
      cmd.state.pending_z_store.image = &img;
      cmd.state.deferred_clear_hold = false;
      hk_deferred_clears_hold_buffer(&cmd, 0x50000000ULL, 0x1000ULL);
      assert(cmd.state.pending_z_store.cs == NULL);
      assert(!cmd.state.deferred_clear_hold);
   }
}

static void
test_lazy_general_non_vdm_deferred_clear(void)
{
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G17P;
   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   hk_render_pack_reset(&cmd.render_pack);
   util_dynarray_init(&cmd.sync_pass_records, NULL);
   util_dynarray_init(&cmd.render_pack_undef_alias_va, NULL);
   util_dynarray_init(&cmd.render_pack_undef_alias_images, NULL);
   util_dynarray_init(&cmd.alias_sites, NULL);
   util_dynarray_init(&cmd.sparse_sites, NULL);

   struct hk_device_memory z_mem = {0};
   struct hk_image z_img = {0};
   z_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   z_img.vk.base.device = &dev.vk;
   z_img.vk.format = VK_FORMAT_D32_SFLOAT;
   z_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   z_img.vk.image_type = VK_IMAGE_TYPE_2D;
   z_img.vk.extent = (VkExtent3D){3840, 2160, 1};
   z_img.vk.mip_levels = 1;
   z_img.vk.array_layers = 1;
   z_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   z_img.plane_count = 1;
   z_img.planes[0].mem = &z_mem;
   z_img.planes[0].addr = 0x50000000ULL;
   z_img.planes[0].layout.size_B = 0x2000000ULL;
   z_img.va_bind_tracked = true;

   struct hk_image_view z_view = {0};
   z_view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   z_view.vk.image = &z_img.vk;
   z_view.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   z_view.vk.format = VK_FORMAT_D32_SFLOAT;
   z_view.vk.level_count = 1;
   z_view.vk.layer_count = 1;
   z_view.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;

   const uint64_t z_bloom = hk_sync_image_bloom(z_img.planes[0].addr);

   /* 1. Non-VDM vkCmdClearDepthStencilImage deferred clear under GENERAL +
    * non_att_visible is returned in lazy_fills_out[] when callers supply it,
    * while hk_take_deferred_clears_ex() (NULL lazy_fills_out) leaves it in
    * deferred_clear[]. */
   VkRenderingAttachmentInfo z_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&z_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {3840, 2160}},
      .layerCount = 1,
      .pDepthAttachment = &z_att,
   };
   VkRenderingInfo copy;
   VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
   struct hk_lazy_clear_vdm_list lazy;
   struct hk_deferred_clear lazy_fills[HK_MAX_DEFERRED_CLEARS];
   unsigned lazy_fill_count = 0;

   hk_sync_reset(&cmd);
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &z_img,
      .aspects = VK_IMAGE_ASPECT_DEPTH_BIT,
      .format = VK_FORMAT_UNDEFINED,
      .value = {.depthStencil = {.depth = 1.0f, .stencil = 0}},
      .from_gfx = false,
      .non_att_visible = true,
      .vdm_cs = NULL,
   };
   const VkRenderingInfo *taken = hk_take_deferred_clears_ex(
      &cmd, &rp, &copy, copy_col, &copy_z, &copy_s, &lazy);
   assert(taken == &copy);
   assert(lazy.count == 0);
   assert(cmd.state.deferred_clear_count == 1);

   taken = hk_take_deferred_clears_full(&cmd, &rp, &copy, copy_col, &copy_z,
                                        &copy_s, &lazy, lazy_fills,
                                        &lazy_fill_count);
   assert(taken == &copy);
   assert(copy.pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(copy.pDepthAttachment->clearValue.depthStencil.depth == 1.0f);
   assert(cmd.state.deferred_clear_count == 0);
   assert(lazy.count == 0);
   assert(lazy_fill_count == 1);
   assert(lazy_fills[0].image == &z_img && lazy_fills[0].vdm_cs == NULL);
   assert(lazy.bloom == z_bloom);
   assert(lazy.zls_store_aspects == VK_IMAGE_ASPECT_DEPTH_BIT);
   assert(lazy.any_store);

   /* 2. LOAD_OP_CLEAR overwrite under GENERAL preserves the pass's own clear
    * value and queues the dead non-VDM clear in lazy_fills_out[]. */
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &z_img,
      .aspects = VK_IMAGE_ASPECT_DEPTH_BIT,
      .value = {.depthStencil = {.depth = 1.0f}},
      .non_att_visible = true,
   };
   z_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   z_att.clearValue.depthStencil.depth = 0.5f;
   z_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   taken = hk_take_deferred_clears_full(&cmd, &rp, &copy, copy_col, &copy_z,
                                        &copy_s, &lazy, lazy_fills,
                                        &lazy_fill_count);
   assert(taken == &copy);
   assert(copy.pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(copy.pDepthAttachment->clearValue.depthStencil.depth == 0.5f);
   assert(cmd.state.deferred_clear_count == 0);
   assert(lazy_fill_count == 1);
   assert(!lazy.any_store);
   assert(lazy.zls_store_aspects == 0);

   /* 3. Negative checks: pending_start_ts, ALIAS_BIT, has_va_alias, untracked,
    * feedback-loop layout, MAY_ALIAS flag, suspending pass all stay DC_KEEP. */
   z_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   z_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
   for (unsigned neg = 0; neg < 7; ++neg) {
      cmd.sync.pending_start_ts.handle = (neg == 0) ? 1u : 0u;
      z_img.vk.create_flags = (neg == 1) ? VK_IMAGE_CREATE_ALIAS_BIT : 0;
      z_img.has_va_alias = (neg == 2) ? 1u : 0u;
      z_img.va_bind_tracked = (neg != 3);
      z_att.imageLayout =
         (neg == 4) ? VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
                    : VK_IMAGE_LAYOUT_GENERAL;
      VkRenderingAttachmentFlagsInfoKHR fb_flags = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
         .flags = VK_ATTACHMENT_DESCRIPTION_MAY_ALIAS_BIT,
      };
      z_att.pNext = (neg == 5) ? &fb_flags : NULL;
      rp.flags = (neg == 6) ? VK_RENDERING_SUSPENDING_BIT : 0;

      cmd.state.deferred_clear_count = 1;
      cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
         .image = &z_img,
         .aspects = VK_IMAGE_ASPECT_DEPTH_BIT,
         .value = {.depthStencil = {.depth = 1.0f}},
         .non_att_visible = true,
      };
      taken = hk_take_deferred_clears_full(&cmd, &rp, &copy, copy_col, &copy_z,
                                           &copy_s, &lazy, lazy_fills,
                                           &lazy_fill_count);
      assert(taken == &copy);
      assert(lazy_fill_count == 0);
      assert(cmd.state.deferred_clear_count == 1);
   }
   cmd.sync.pending_start_ts.handle = 0;
   z_img.vk.create_flags = 0;
   z_img.has_va_alias = 0;
   z_img.va_bind_tracked = true;
   z_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   z_att.pNext = NULL;
   rp.flags = 0;

   /* 3b. Positive: secondary-CB primary passes take lazy CDM fill clears. */
   rp.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &z_img,
      .aspects = VK_IMAGE_ASPECT_DEPTH_BIT,
      .value = {.depthStencil = {.depth = 1.0f}},
      .non_att_visible = true,
   };
   taken = hk_take_deferred_clears_full(&cmd, &rp, &copy, copy_col, &copy_z,
                                        &copy_s, &lazy, lazy_fills,
                                        &lazy_fill_count);
   assert(taken == &copy);
   assert(lazy_fill_count == 1);
   assert(cmd.state.deferred_clear_count == 0);
   rp.flags = 0;

   /* 4. Forgetting a lazy CDM clear stream preserves transitive V0 -> CDM -> V1
    * and pending st->req cross-engine dependencies. */
   hk_sync_reset(&cmd);
   struct hk_cs *v0 = record_render(&cmd);
   hk_sync_barrier(&cmd, HK_SYNC_GFX, HK_SYNC_XFER);

   hk_sync_xfer_begin(&cmd);
   struct hk_cs *cdm = hk_cs_create(&cmd, true);
   assert(cdm);
   list_addtail(&cdm->node, &cmd.control_streams);
   hk_sync_stream_created(&cmd, cdm, &cmd.current_cs.cs, true);
   hk_sync_xfer_end(&cmd);
   cmd.current_cs.cs = NULL;
   assert(cdm->sync.dep[HK_SYNC_VDM].cut == v0);

   hk_sync_barrier(&cmd, HK_SYNC_XFER, HK_SYNC_ALL);
   struct hk_cs *v1 = record_render(&cmd);
   assert(v1->sync.dep[HK_SYNC_CDM].cut == cdm);
   v1->sync.dep[HK_SYNC_VDM].cut = NULL;

   const unsigned comp_idx = util_logbase2(HK_SYNC_COMPUTE);
   hk_sync_barrier(&cmd, HK_SYNC_XFER, HK_SYNC_COMPUTE);
   cmd.sync.req[comp_idx][HK_SYNC_CDM].cut = cdm;
   cmd.sync.req[comp_idx][HK_SYNC_VDM].cut = NULL;
   cmd.sync.last_heap_slot[0][HK_SYNC_CDM] = cdm;

   uint32_t cdm_words[4] = {0};
   uint32_t other_word = 0;
   cdm->start = cdm_words;
   cdm->current = cdm_words + 4;
   cdm->alias_sites = 1;
   cdm->sparse_sites = 1;
   const struct hk_alias_site keep_alias = {.word = &other_word, .value = 1};
   const struct hk_alias_site drop_alias = {.word = &cdm_words[2], .value = 2};
   util_dynarray_append(&cmd.alias_sites, keep_alias);
   util_dynarray_append(&cmd.alias_sites, drop_alias);
   const struct hk_sparse_site keep_sparse = {.word = &other_word, .value = 3};
   const struct hk_sparse_site drop_sparse = {.word = &cdm_words[1], .value = 4};
   util_dynarray_append(&cmd.sparse_sites, keep_sparse);
   util_dynarray_append(&cmd.sparse_sites, drop_sparse);

   hk_sync_apply_dep(&cmd, v1, cdm->sync.dep);
   hk_drop_deferred_clear_vdm(&cmd, cdm);
   assert(v1->sync.dep[HK_SYNC_CDM].cut == NULL);
   assert(v1->sync.dep[HK_SYNC_VDM].cut == v0);
   assert(cmd.sync.req[comp_idx][HK_SYNC_CDM].cut == NULL);
   assert(cmd.sync.req[comp_idx][HK_SYNC_VDM].cut == v0);
   assert(cmd.sync.last_heap_slot[0][HK_SYNC_CDM] == NULL);
   assert(util_dynarray_num_elements(&cmd.alias_sites, struct hk_alias_site) == 1);
   assert(util_dynarray_element(&cmd.alias_sites, struct hk_alias_site, 0)->word ==
          &other_word);
   assert(util_dynarray_num_elements(&cmd.sparse_sites, struct hk_sparse_site) == 1);
   assert(util_dynarray_element(&cmd.sparse_sites, struct hk_sparse_site, 0)->word ==
          &other_word);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.alias_sites);
   util_dynarray_fini(&cmd.sparse_sites);
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_barrier_pending_z_store(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;
   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd.used_gfx = true;
   list_inithead(&cmd.control_streams);

   struct hk_cs prev_cs = {0};
   agx_pack(&prev_cs.cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.s_store = true;
   }

   struct hk_device_memory z_mem = {0}, other_mem = {0};
   struct hk_image z_img = {0}, other_img = {0}, alias_img = {0};
   z_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   z_img.vk.base.device = &dev.vk;
   z_img.vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   z_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   z_img.vk.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   z_img.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   z_img.vk.image_type = VK_IMAGE_TYPE_2D;
   z_img.vk.extent = (VkExtent3D){3840, 2160, 1};
   z_img.vk.mip_levels = z_img.vk.array_layers = 1;
   z_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   z_img.plane_count = 2;
   z_img.planes[0].mem = &z_mem;
   z_img.planes[0].addr = 0x60000000ULL;
   z_img.planes[0].layout.size_B = 0x2000000ULL;
   z_img.planes[1].mem = &z_mem;
   z_img.planes[1].addr = 0x62000000ULL;
   z_img.planes[1].layout.size_B = 0x800000ULL;
   z_img.va_bind_tracked = true;

   other_img = z_img;
   other_img.plane_count = 1;
   other_img.planes[0].mem = &other_mem;
   other_img.planes[0].addr = 0x70000000ULL;
   other_img.planes[0].layout.size_B = 0x100000ULL;

   alias_img = z_img;
   alias_img.plane_count = 1;
   alias_img.planes[0].mem = &z_mem;
   alias_img.planes[0].addr = 0x62000000ULL;
   alias_img.planes[0].layout.size_B = 0x100000ULL;

   struct hk_buffer disjoint_buf = {0}, overlap_buf = {0};
   disjoint_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   disjoint_buf.vk.size = 0x10000ULL;
   disjoint_buf.vk.device_address = 0x80000000ULL;
   overlap_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   overlap_buf.vk.size = 0x10000ULL;
   overlap_buf.vk.device_address = 0x62004000ULL;

   const struct hk_pending_z_store base = {
      .cs = &prev_cs,
      .image = &z_img,
      .aspects = VK_IMAGE_ASPECT_STENCIL_BIT,
      .can_carry = true,
      .carried = true,
      .depth_bloom = hk_sync_image_bloom(z_img.planes[0].addr),
      .stencil_bloom = hk_sync_image_bloom(z_img.planes[1].addr),
      .alias_gen = 7,
   };
   dev.image_va_alias_gen = 7;

   /* 1. Non-host global memory barrier + disjoint buffer barrier + non-host
    * layout transition on z_img preserve both out-of-pass and in-pass carried
    * pending_z_store. */
   VkMemoryBarrier2 mem_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   VkBufferMemoryBarrier2 buf_bar = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = hk_buffer_to_handle(&disjoint_buf),
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   VkImageMemoryBarrier2 img_bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&z_img),
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mem_bar,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &buf_bar,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &img_bar,
   };
   cmd.state.pending_z_store = base;
   cmd.sync.in_pass = true;
   cmd.state.gfx.render.carried_z_store = base;
   hk_barrier_pending_z_store(&cmd, &dep);
   assert(cmd.state.pending_z_store.cs == &prev_cs);
   assert(cmd.state.gfx.render.carried_z_store.cs == &prev_cs);

   /* 2. Host access invalidates both out-of-pass and in-pass carried slots. */
   mem_bar.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
   hk_barrier_pending_z_store(&cmd, &dep);
   assert(cmd.state.pending_z_store.cs == NULL);
   assert(cmd.state.gfx.render.carried_z_store.cs == NULL);
   mem_bar.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;

   /* 3. Overlapping buffer barrier invalidates. */
   buf_bar.buffer = hk_buffer_to_handle(&overlap_buf);
   cmd.state.pending_z_store = base;
   hk_barrier_pending_z_store(&cmd, &dep);
   assert(cmd.state.pending_z_store.cs == NULL);
   buf_bar.buffer = hk_buffer_to_handle(&disjoint_buf);

   /* 4. Queue family transfer, PRESENT_SRC, VK_NULL_HANDLE, and VA-overlapping
    * image barriers all invalidate. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      VkImageMemoryBarrier2 ib = img_bar;
      if (mode == 0) {
         ib.srcQueueFamilyIndex = 0;
         ib.dstQueueFamilyIndex = 1;
      } else if (mode == 1) {
         ib.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
      } else if (mode == 2) {
         ib.image = VK_NULL_HANDLE;
      } else {
         ib.image = hk_image_to_handle(&alias_img);
      }
      VkDependencyInfo d = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib,
      };
      cmd.state.pending_z_store = base;
      hk_barrier_pending_z_store(&cmd, &d);
      assert(cmd.state.pending_z_store.cs == NULL);
   }

   /* 5. Disjoint image barrier on other_img preserves pending_z_store. */
   img_bar.image = hk_image_to_handle(&other_img);
   cmd.state.pending_z_store = base;
   hk_barrier_pending_z_store(&cmd, &dep);
   assert(cmd.state.pending_z_store.cs == &prev_cs);

   /* 5b. Unrelated TRANSFER -> HOST memory barrier (e.g. draining a disjoint
    * buffer marker) preserves pending_z_store, whereas chaining
    * LATE_FRAGMENT_TESTS -> TRANSFER before TRANSFER -> HOST invalidates it. */
   const VkMemoryBarrier2 xfer_host_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo xfer_host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &xfer_host_mb,
   };
   cmd.state.pending_z_store = base;
   hk_barrier_pending_z_store(&cmd, &xfer_host_dep);
   assert(cmd.state.pending_z_store.cs == &prev_cs);

   /* Two barriers in the same VkDependencyInfo do not chain into one another,
    * while a subsequent TRANSFER -> HOST barrier follows the recorded chain. */
   const VkMemoryBarrier2 chain_pair[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      },
      xfer_host_mb,
   };
   const VkDependencyInfo chain_pair_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 2,
      .pMemoryBarriers = chain_pair,
   };
   cmd.state.pending_z_store = base;
   hk_barrier_pending_z_store(&cmd, &chain_pair_dep);
   assert(cmd.state.pending_z_store.cs == &prev_cs);
   hk_barrier_pending_z_store(&cmd, &xfer_host_dep);
   assert(cmd.state.pending_z_store.cs == NULL);

   /* Execution-only LATE_FRAGMENT_TESTS -> HOST followed by HOST -> HOST
    * HOST_READ invalidates via host_stage_reached. */
   const VkMemoryBarrier2 to_host_exec = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
   };
   const VkMemoryBarrier2 host_to_host_read = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo to_host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &to_host_exec,
   };
   const VkDependencyInfo host_read_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &host_to_host_read,
   };
   cmd.state.pending_z_store = base;
   hk_barrier_pending_z_store(&cmd, &to_host_dep);
   assert(cmd.state.pending_z_store.cs == &prev_cs);
   hk_barrier_pending_z_store(&cmd, &host_read_dep);
   assert(cmd.state.pending_z_store.cs == NULL);

   /* Direct host access on z_img's own image barrier invalidates, while host
    * access on a disjoint image or buffer barrier preserves pending_z_store. */
   {
      VkImageMemoryBarrier2 host_ib = img_bar;
      host_ib.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      host_ib.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
      VkDependencyInfo d = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &host_ib,
      };
      host_ib.image = hk_image_to_handle(&other_img);
      cmd.state.pending_z_store = base;
      hk_barrier_pending_z_store(&cmd, &d);
      assert(cmd.state.pending_z_store.cs == &prev_cs);

      host_ib.image = hk_image_to_handle(&z_img);
      cmd.state.pending_z_store = base;
      hk_barrier_pending_z_store(&cmd, &d);
      assert(cmd.state.pending_z_store.cs == NULL);

      VkBufferMemoryBarrier2 host_bb = buf_bar;
      host_bb.buffer = hk_buffer_to_handle(&disjoint_buf);
      host_bb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      host_bb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
      VkDependencyInfo bd = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &host_bb,
      };
      cmd.state.pending_z_store = base;
      hk_barrier_pending_z_store(&cmd, &bd);
      assert(cmd.state.pending_z_store.cs == &prev_cs);
   }

   /* 6. hk_defer_clear() on carried pending_z_store refuses to kill when
    * image_va_alias_gen moved, and kills cleanly when it still matches. */
   const VkClearValue clear_val = {.depthStencil = {.depth = 1.0f, .stencil = 0}};
   const VkImageAspectFlags clear_aspects =
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   const VkImageSubresourceRange full_range = {
      .aspectMask = clear_aspects,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   cmd.sync.in_pass = false;
   dev.image_va_alias_gen = 8;
   cmd.state.pending_z_store = base;
   assert(hk_defer_clear(&cmd, &z_img, clear_aspects, &clear_val, 1,
                         &full_range));
   assert(cmd.state.pending_z_store.cs == NULL);
   {
      agx_unpack(NULL, &prev_cs.cr.zls_control, ZLS_CONTROL, zc);
      assert(zc.s_store);
   }

   cmd.state.deferred_clear_count = 0;
   dev.image_va_alias_gen = 7;
   cmd.state.pending_z_store = base;
   assert(hk_defer_clear(&cmd, &z_img, clear_aspects, &clear_val, 1,
                         &full_range));
   assert(cmd.state.pending_z_store.cs == NULL);
   {
      agx_unpack(NULL, &prev_cs.cr.zls_control, ZLS_CONTROL, zc);
      assert(!zc.s_store);
   }
}

static unsigned
count_streams(const struct hk_cmd_buffer *cmd, enum hk_cs_type type)
{
   unsigned n = 0;
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == type)
         n++;
   }
   return n;
}

static struct hk_cs *
push_deferred_clear_vdm(struct hk_cmd_buffer *cmd, struct hk_image *img,
                        VkImageAspectFlags aspects, VkFormat fmt,
                        bool from_gfx)
{
   if (!from_gfx)
      hk_sync_xfer_begin(cmd);
   struct hk_cs *cs = record_render(cmd);
   if (!from_gfx)
      hk_sync_xfer_end(cmd);

   assert(cmd->state.deferred_clear_count < HK_MAX_DEFERRED_CLEARS);
   struct hk_deferred_clear *e =
      &cmd->state.deferred_clear[cmd->state.deferred_clear_count++];
   *e = (struct hk_deferred_clear){
      .image = img,
      .aspects = aspects,
      .format = fmt,
      .from_gfx = from_gfx,
      .vdm_cs = cs,
   };
   memcpy(e->gfx_dep, cs->sync.dep, sizeof(e->gfx_dep));
   return cs;
}

static void
reset_coalesce_cmd(struct hk_cmd_buffer *cmd, struct hk_cmd_pool *pool)
{
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool->free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   hk_sync_reset(cmd);
   cmd->state.deferred_clear_count = 0;
   cmd->current_cs.gfx = NULL;
   cmd->current_cs.cs = NULL;
   cmd->uploader.main.offset = 0;
   cmd->uploader.streams.offset = 0;
   mock_coalesce_count = 0;
   fill_count = 0;
   fast_clear_count = 0;
   last_fill_cs = NULL;
}

/* A kept render that clears 100 MiB or more of compressed colour becomes a
 * fast clear when a render pass flushes it.
 */
static void
test_large_clear_kept_vdm_becomes_fill(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   /* 8 B/px: 4096x3200 is exactly 100 MiB. */
   struct hk_device_memory mem = {0};
   struct hk_image large = make_clear_test_image(
      &mem, 0x10000000ULL, 0x8000000ULL, 4096, 3200,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1, 1);
   compress_clear_test_image(&large);
   struct hk_image below = make_clear_test_image(
      &mem, 0x20000000ULL, 0x8000000ULL, 4096, 3199,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1, 1);
   compress_clear_test_image(&below);
   struct hk_image plain = make_clear_test_image(
      &mem, 0x30000000ULL, 0x100000ULL, 256, 256, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1, 1);

   /* A pass that touches none of the images. It flushes the entries that are
    * marked non_att_visible.
    */
   const VkRenderingInfo other_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {64, 64}},
      .layerCount = 1,
   };

   enum large_case {
      LARGE_ON_G15,
      LARGE_ON_G16,
      /* The fill would leave stale metadata. */
      LARGE_ON_G17,
      /* One render, the uncompressed target first. */
      LARGE_SHARES_RENDER,
      LARGE_BELOW_MIN,
      LARGE_SWEPT,
      LARGE_DROP_REFUSED,
      /* A second render that the pass does not flush. */
      LARGE_WITH_KEPT,
      LARGE_CASES,
   };

   for (enum large_case c = 0; c < LARGE_CASES; ++c) {
      dev.dev.chip = c == LARGE_ON_G16   ? AGX_CHIP_G16G
                     : c == LARGE_ON_G17 ? AGX_CHIP_G17S
                                         : AGX_CHIP_G15C;
      reset_coalesce_cmd(&cmd, &pool);

      large.g17p_storage_decomp = c == LARGE_SWEPT;
      large.g17p_storage_uncomp_mips = c == LARGE_SWEPT ? BITFIELD_BIT(0) : 0;
      if (c == LARGE_SWEPT) {
         assert(hk_whole_layer_uses_fast_clear(&cmd, &large, 0, 0, 0, 1,
                                              false));
         const struct hk_g17p_storage_use use = {.image = &large, .sweeps = 1};
         util_dynarray_append_typed(&cmd.g17p_storage.uses,
                                   struct hk_g17p_storage_use, use);
         assert(!hk_whole_layer_uses_fast_clear(&cmd, &large, 0, 0, 0, 1,
                                               false));
         assert(cmd.g17p_storage.uncomp_writes.size == 0);
      }

      struct hk_image *first = c == LARGE_SHARES_RENDER ? &plain
                               : c == LARGE_BELOW_MIN   ? &below
                                                        : &large;
      struct hk_cs *cs =
         push_deferred_clear_vdm(&cmd, first, VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_FORMAT_R16G16B16A16_SFLOAT, true);
      cmd.state.deferred_clear[0].non_att_visible = true;
      if (c == LARGE_SHARES_RENDER) {
         cmd.state.deferred_clear[1] = cmd.state.deferred_clear[0];
         cmd.state.deferred_clear[1].image = &large;
         cmd.state.deferred_clear_count = 2;
      }

      struct hk_cs *kept = NULL;
      if (c == LARGE_WITH_KEPT) {
         kept = push_deferred_clear_vdm(&cmd, &plain, VK_IMAGE_ASPECT_COLOR_BIT,
                                        VK_FORMAT_R16G16B16A16_SFLOAT, true);
      }

      const bool filled = hk_flush_deferred_clears_for_render_ex(
         &cmd, &other_rp, NULL, c != LARGE_DROP_REFUSED);
      assert(!vk_command_buffer_has_error(&cmd.vk));

      const bool fills =
         c == LARGE_ON_G15 || c == LARGE_ON_G16 || c == LARGE_WITH_KEPT;
      assert(filled == fills);
      util_dynarray_fini(&cmd.g17p_storage.uses);
      assert(fast_clear_count == fills);
      assert(fill_count == 0);
      assert(count_streams(&cmd, HK_CS_CDM) == fills);
      if (kept) {
         assert(count_streams(&cmd, HK_CS_VDM) == 1);
         assert(cmd.state.deferred_clear_count == 1);
         assert(cmd.state.deferred_clear[0].vdm_cs == kept);
         assert(cmd.state.deferred_clear[0].carried_across_draw);
      } else {
         assert(count_streams(&cmd, HK_CS_VDM) == !fills);
         assert(fills || list_first_entry(&cmd.control_streams, struct hk_cs,
                                          node) == cs);
         assert(cmd.state.deferred_clear_count == 0);
      }
   }

   reset_coalesce_cmd(&cmd, &pool);
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_coalesce_deferred_clear_vdms(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[2 * 1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory mem = {0};
   mock_coalesce_render = true;

   /* 1. G17S & G18G: 8x 4B compressed colour + 1x compressed D32S8 (9 kept
    * VDMs) coalesce into 1 multi-attachment VDM with 0 compute fills. */
   static const enum agx_chip stale_chips[] = {AGX_CHIP_G17S, AGX_CHIP_G18G};
   for (unsigned ci = 0; ci < ARRAY_SIZE(stale_chips); ++ci) {
      dev.dev.chip = stale_chips[ci];
      reset_coalesce_cmd(&cmd, &pool);

      struct hk_image rts[8];
      for (unsigned i = 0; i < 8; ++i) {
         rts[i] = make_clear_test_image(
            &mem, 0x10000000ULL + (uint64_t)i * 0x1000000ULL, 0x800000ULL,
            3024, 1964, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0, 1, 1);
         rts[i].planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
         compress_clear_test_image(&rts[i]);
         push_deferred_clear_vdm(&cmd, &rts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_FORMAT_R8G8B8A8_UNORM, true);
      }
      struct hk_image ds = make_clear_test_image(
         &mem, 0x20000000ULL, 0x800000ULL, 3024, 1964,
         VK_FORMAT_D32_SFLOAT_S8_UINT,
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT,
         0, 1, 1);
      compress_clear_test_image(&ds);
      push_deferred_clear_vdm(
         &cmd, &ds, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
         VK_FORMAT_UNDEFINED, true);

      assert(count_streams(&cmd, HK_CS_VDM) == 9);
      hk_flush_deferred_clears(&cmd);
      assert(cmd.state.deferred_clear_count == 0);
      assert(mock_coalesce_count == 1);
      assert(mock_coalesce_recs[0].color_count == 8);
      assert(mock_coalesce_recs[0].depth_img == &ds);
      assert(mock_coalesce_recs[0].stencil_img == &ds);
      assert(mock_coalesce_recs[0].width == 3024 &&
             mock_coalesce_recs[0].height == 1964);
      assert(count_streams(&cmd, HK_CS_VDM) == 1);
      assert(count_streams(&cmd, HK_CS_CDM) == 0);
      assert(fill_count == 0 && fast_clear_count == 0);
   }

   /* 2. Mixed compressed + uncompressed flush: uncompressed VDM drops to a
    * CDM fill, remaining 2 compressed VDMs coalesce into 1 VDM, and the
    * uncompressed entry's gfx_dep[VDM].cut is upgraded without dangling. */
   dev.dev.chip = AGX_CHIP_G17S;
   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_image c0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 1024, 1024,
         VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
         1, 1);
      c0.planes[0].layout.format = PIPE_FORMAT_R16G16_FLOAT;
      compress_clear_test_image(&c0);
      struct hk_image c1 = c0;
      c1.planes[0].addr = 0x11000000ULL;
      struct hk_image u0 = make_clear_test_image(
         &mem, 0x12000000ULL, 0x400000ULL, 1024, 1024, VK_FORMAT_R32_UINT,
         VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1,
         1);
      u0.planes[0].layout.format = PIPE_FORMAT_R32_UINT;

      struct hk_cs *v0 = push_deferred_clear_vdm(
         &cmd, &c0, VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R16G16_SFLOAT, true);
      struct hk_cs *v1 = push_deferred_clear_vdm(
         &cmd, &c1, VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R16G16_SFLOAT, true);
      hk_sync_barrier(&cmd, HK_SYNC_GFX, HK_SYNC_GFX);
      struct hk_cs *vu = push_deferred_clear_vdm(
         &cmd, &u0, VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R32_UINT, true);
      assert(vu->sync.dep[HK_SYNC_VDM].cut == v1);
      assert(cmd.state.deferred_clear[2].gfx_dep[HK_SYNC_VDM].cut == v1);
      (void)v0;

      hk_flush_deferred_clears(&cmd);
      assert(mock_coalesce_count == 1);
      assert(mock_coalesce_recs[0].color_count == 2);
      assert(count_streams(&cmd, HK_CS_VDM) == 1);
      assert(count_streams(&cmd, HK_CS_CDM) == 1);
      assert(fill_count == 1);
      assert(last_fill_cs->sync.dep[HK_SYNC_VDM].cut ==
             mock_coalesce_recs[0].cs);
   }

   /* 3. Depth-only + stencil-only on the same image merge into 1 VDM; two
    * distinct depth/stencil images cannot share one pass and stay untouched. */
   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_image ds = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 512, 512,
         VK_FORMAT_D32_SFLOAT_S8_UINT,
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT,
         0, 1, 1);
      compress_clear_test_image(&ds);
      push_deferred_clear_vdm(&cmd, &ds, VK_IMAGE_ASPECT_DEPTH_BIT,
                              VK_FORMAT_UNDEFINED, true);
      push_deferred_clear_vdm(&cmd, &ds, VK_IMAGE_ASPECT_STENCIL_BIT,
                              VK_FORMAT_UNDEFINED, true);
      hk_flush_deferred_clears(&cmd);
      assert(mock_coalesce_count == 1);
      assert(mock_coalesce_recs[0].depth_img == &ds);
      assert(mock_coalesce_recs[0].stencil_img == &ds);
      assert(count_streams(&cmd, HK_CS_VDM) == 1);
   }

   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_image ds0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 512, 512, VK_FORMAT_D32_SFLOAT,
         VK_IMAGE_ASPECT_DEPTH_BIT,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT,
         0, 1, 1);
      compress_clear_test_image(&ds0);
      struct hk_image ds1 = ds0;
      ds1.planes[0].addr = 0x11000000ULL;
      struct hk_cs *v0 = push_deferred_clear_vdm(
         &cmd, &ds0, VK_IMAGE_ASPECT_DEPTH_BIT, VK_FORMAT_UNDEFINED, true);
      struct hk_cs *v1 = push_deferred_clear_vdm(
         &cmd, &ds1, VK_IMAGE_ASPECT_DEPTH_BIT, VK_FORMAT_UNDEFINED, true);
      hk_flush_deferred_clears(&cmd);
      assert(mock_coalesce_count == 0);
      assert(count_streams(&cmd, HK_CS_VDM) == 2);
      assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == v0);
      assert(list_last_entry(&cmd.control_streams, struct hk_cs, node) == v1);
   }

   /* 4. Leading singleton extent is trimmed untouched; trailing pair coalesces.
    * Interleaved extents [3024, 1512, 3024] coalesce to 2 VDMs. */
   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_image small = make_clear_test_image(
         &mem, 0x10000000ULL, 0x200000ULL, 1512, 982, VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
         1, 1);
      small.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      compress_clear_test_image(&small);
      struct hk_image big0 = make_clear_test_image(
         &mem, 0x11000000ULL, 0x400000ULL, 3024, 1964,
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
         1, 1);
      big0.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      compress_clear_test_image(&big0);
      struct hk_image big1 = big0;
      big1.planes[0].addr = 0x12000000ULL;

      struct hk_cs *v_small = push_deferred_clear_vdm(
         &cmd, &small, VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R8G8B8A8_UNORM,
         true);
      push_deferred_clear_vdm(&cmd, &big0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R8G8B8A8_UNORM, true);
      push_deferred_clear_vdm(&cmd, &big1, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R8G8B8A8_UNORM, true);
      hk_flush_deferred_clears(&cmd);
      assert(mock_coalesce_count == 1);
      assert(mock_coalesce_recs[0].color_count == 2);
      assert(mock_coalesce_recs[0].width == 3024);
      assert(count_streams(&cmd, HK_CS_VDM) == 2);
      assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) ==
             v_small);
   }

   /* 5. Tilebuffer guard: 5x RGBA32F on G17S (64 KiB -> 80 B/px shrinks tile)
    * splits into 4 + 1; 5x RGBA16F splits into 4 + 1 on G17P (32 KiB) and
    * coalesces into 1 VDM on G17S (64 KiB). */
   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_image r32[5];
      for (unsigned i = 0; i < 5; ++i) {
         r32[i] = make_clear_test_image(
            &mem, 0x10000000ULL + (uint64_t)i * 0x1000000ULL, 0x800000ULL,
            1024, 1024, VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0, 1, 1);
         r32[i].planes[0].layout.format = PIPE_FORMAT_R32G32B32A32_FLOAT;
         compress_clear_test_image(&r32[i]);
         push_deferred_clear_vdm(&cmd, &r32[i], VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_FORMAT_R32G32B32A32_SFLOAT, true);
      }
      hk_flush_deferred_clears(&cmd);
      assert(mock_coalesce_count == 2);
      assert(mock_coalesce_recs[0].color_count == 4);
      assert(mock_coalesce_recs[1].color_count == 1);
      assert(count_streams(&cmd, HK_CS_VDM) == 2);
   }

   {
      VkFormat r16_5[5] = {
         VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R16G16B16A16_SFLOAT,
      };
      dev.dev.chip = AGX_CHIP_G17P;
      assert(hk_deferred_clear_tilebuffer_fits(&dev, r16_5, 4));
      assert(!hk_deferred_clear_tilebuffer_fits(&dev, r16_5, 5));
      dev.dev.chip = AGX_CHIP_G17S;
      assert(hk_deferred_clear_tilebuffer_fits(&dev, r16_5, 5));
   }

   /* 6. Sync preservation: external incoming VDM/CDM dependencies are unioned
    * (with internal edges stripped to prev_vdm, never self-wait) and outgoing
    * barriers recorded before flush are upgraded to the coalesced VDM. */
   dev.dev.chip = AGX_CHIP_G17S;
   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_cs *prev_vdm = record_render(&cmd);
      struct hk_cs *prev_cdm = hk_cmd_buffer_get_cs(&cmd, true);
      prev_cdm->stats.cmds++;
      hk_cmd_buffer_end_compute(&cmd);
      hk_sync_barrier(&cmd, HK_SYNC_GFX | HK_SYNC_COMPUTE, HK_SYNC_GFX);

      struct hk_image c0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 1024, 1024,
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
         1, 1);
      c0.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      compress_clear_test_image(&c0);
      struct hk_image c1 = c0;
      c1.planes[0].addr = 0x11000000ULL;

      struct hk_cs *o0 = push_deferred_clear_vdm(
         &cmd, &c0, VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R8G8B8A8_UNORM, true);
      hk_sync_barrier(&cmd, HK_SYNC_GFX, HK_SYNC_GFX);
      struct hk_cs *o1 = push_deferred_clear_vdm(
         &cmd, &c1, VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R8G8B8A8_UNORM, true);
      assert(o1->sync.dep[HK_SYNC_VDM].cut == o0);

      hk_sync_barrier(&cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
      const unsigned comp_idx = util_logbase2(HK_SYNC_COMPUTE);
      assert(cmd.sync.req[comp_idx][HK_SYNC_VDM].cut == o1);

      hk_flush_deferred_clears(&cmd);
      assert(mock_coalesce_count == 1);
      struct hk_cs *new0 = mock_coalesce_recs[0].cs;
      assert(new0->sync.dep[HK_SYNC_VDM].cut == prev_vdm);
      assert(new0->sync.dep[HK_SYNC_CDM].cut == prev_cdm);
      assert(cmd.sync.req[comp_idx][HK_SYNC_VDM].cut == new0);

      struct hk_cs *after = hk_cmd_buffer_get_cs(&cmd, true);
      after->stats.cmds++;
      assert(after->sync.dep[HK_SYNC_VDM].cut == new0);
   }

   /* 7. Fail-closed guards: intervening work breaks tail contiguity, stamped
    * VDMs are excluded, and different from_gfx classes are never mixed. */
   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_image c0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 512, 512, VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
         1, 1);
      c0.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      compress_clear_test_image(&c0);
      struct hk_image c1 = c0;
      c1.planes[0].addr = 0x11000000ULL;

      push_deferred_clear_vdm(&cmd, &c0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R8G8B8A8_UNORM, true);
      struct hk_cs *mid = record_render(&cmd);
      mid->stats.cmds = 1;
      push_deferred_clear_vdm(&cmd, &c1, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R8G8B8A8_UNORM, true);
      hk_flush_deferred_clears(&cmd);
      assert(mock_coalesce_count == 0);
      assert(count_streams(&cmd, HK_CS_VDM) == 3);
   }

   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_image c0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 512, 512, VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
         1, 1);
      c0.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      compress_clear_test_image(&c0);
      struct hk_image c1 = c0;
      c1.planes[0].addr = 0x11000000ULL;

      struct hk_cs *o0 = push_deferred_clear_vdm(
         &cmd, &c0, VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R8G8B8A8_UNORM, true);
      o0->timestamp.end.handle = 1;
      push_deferred_clear_vdm(&cmd, &c1, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R8G8B8A8_UNORM, true);
      hk_flush_deferred_clears(&cmd);
      assert(mock_coalesce_count == 0);
      assert(count_streams(&cmd, HK_CS_VDM) == 2);
   }

   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_image c0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 512, 512, VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
         1, 1);
      c0.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      compress_clear_test_image(&c0);
      struct hk_image c1 = c0;
      c1.planes[0].addr = 0x11000000ULL;

      push_deferred_clear_vdm(&cmd, &c0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R8G8B8A8_UNORM, true);
      push_deferred_clear_vdm(&cmd, &c1, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R8G8B8A8_UNORM, false);
      hk_flush_deferred_clears(&cmd);
      assert(mock_coalesce_count == 0);
      assert(count_streams(&cmd, HK_CS_VDM) == 2);
   }

   /* 8. VA-aliasing images are never reordered or placed in the same batch:
    * [c0(X), c1(X)] stays 2 untouched VDMs; [c0(X), c1(X), c2(Y)] leaves c0
    * untouched in front and coalesces only the conflict-free tail [c1, c2]. */
   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_image c0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 512, 512, VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
      c0.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      compress_clear_test_image(&c0);
      struct hk_image c1 = c0;
      c1.planes[0].addr = 0x10000000ULL;

      struct hk_cs *v0 = push_deferred_clear_vdm(
         &cmd, &c0, VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R8G8B8A8_UNORM, true);
      struct hk_cs *v1 = push_deferred_clear_vdm(
         &cmd, &c1, VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R8G8B8A8_UNORM, true);
      hk_flush_deferred_clears(&cmd);
      assert(mock_coalesce_count == 0);
      assert(count_streams(&cmd, HK_CS_VDM) == 2);
      assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == v0);
      assert(list_last_entry(&cmd.control_streams, struct hk_cs, node) == v1);
   }

   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_image c0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 512, 512, VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
      c0.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      compress_clear_test_image(&c0);
      struct hk_image c1 = c0;
      /* Overlapping VA range with c0. */
      c1.planes[0].addr = 0x10000000ULL;
      struct hk_image c2 = c0;
      c2.planes[0].addr = 0x12000000ULL;

      struct hk_cs *v0 = push_deferred_clear_vdm(
         &cmd, &c0, VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R8G8B8A8_UNORM, true);
      push_deferred_clear_vdm(&cmd, &c1, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R8G8B8A8_UNORM, true);
      push_deferred_clear_vdm(&cmd, &c2, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R8G8B8A8_UNORM, true);
      hk_flush_deferred_clears(&cmd);
      /* c0 stays untouched in front; conflict-free tail [c1, c2] coalesces. */
      assert(mock_coalesce_count == 1);
      assert(mock_coalesce_recs[0].color_count == 2);
      assert(mock_coalesce_recs[0].color_imgs[0] == &c1);
      assert(mock_coalesce_recs[0].color_imgs[1] == &c2);
      assert(count_streams(&cmd, HK_CS_VDM) == 2);
      assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == v0);
   }

   mock_coalesce_render = false;
   reset_coalesce_cmd(&cmd, &pool);
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_cross_cb_end_keep_vdm_and_cclear(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[2 * 1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);
   cmd.zclear.enabled = true;

   struct hk_device_memory mem = {0};
   mock_coalesce_render = true;

   /* 1. ORDERED_PARTIAL_RENDERS (load_hazard_frag) keeps an uncompressed
    * graphics clear-only VDM at vkEndCommandBuffer() and registers it with
    * hk_cclear. */
   dev.load_hazard_frag = true;
   reset_coalesce_cmd(&cmd, &pool);
   cmd.cclear.layer_count = 0;
   {
      struct hk_image u0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 1024, 1024, VK_FORMAT_R32_UINT,
         VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1,
         1);
      u0.planes[0].layout.format = PIPE_FORMAT_R32_UINT;
      u0.planes[0].layout.depth_px = 1;
      push_deferred_clear_vdm(&cmd, &u0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R32_UINT, true);
      cmd.state.deferred_clear[0].value.color.uint32[0] = 17;

      cmd.state.deferred_clear_flushing_at_end = true;
      hk_flush_deferred_clears(&cmd);
      cmd.state.deferred_clear_flushing_at_end = false;

      assert(cmd.state.deferred_clear_count == 0);
      assert(count_streams(&cmd, HK_CS_VDM) == 1);
      assert(count_streams(&cmd, HK_CS_CDM) == 0);
      assert(fill_count == 0 && fast_clear_count == 0);
      assert(cmd.cclear.layer_count == 1);
      assert(cmd.cclear.layers[0].value.uint32[0] == 17);
   }

   /* 2. Open earlier compute stream ahead of trailing compressed + uncompressed
    * clear VDMs closes cleanly at vkEndCommandBuffer(), allowing all 3 clears
    * to coalesce into 1 VDM and arm hk_cclear on all 3 targets. */
   dev.load_hazard_frag = true;
   reset_coalesce_cmd(&cmd, &pool);
   cmd.cclear.layer_count = 0;
   {
      struct hk_cs *open_cdm = hk_cmd_buffer_get_cs(&cmd, true);
      assert(open_cdm != NULL);
      open_cdm->stats.cmds++;

      struct hk_image c0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 1024, 1024,
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
         1, 1);
      c0.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      compress_clear_test_image(&c0);
      struct hk_image c1 = c0;
      c1.planes[0].addr = 0x11000000ULL;
      struct hk_image u0 = make_clear_test_image(
         &mem, 0x12000000ULL, 0x400000ULL, 1024, 1024, VK_FORMAT_R32_UINT,
         VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1,
         1);
      u0.planes[0].layout.format = PIPE_FORMAT_R32_UINT;
      u0.planes[0].layout.depth_px = 1;

      push_deferred_clear_vdm(&cmd, &c0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R8G8B8A8_UNORM, true);
      push_deferred_clear_vdm(&cmd, &c1, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R8G8B8A8_UNORM, true);
      push_deferred_clear_vdm(&cmd, &u0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R32_UINT, true);
      cmd.state.deferred_clear[2].value.color.uint32[0] = 23;
      assert(cmd.current_cs.cs == open_cdm);

      cmd.state.deferred_clear_flushing_at_end = true;
      hk_flush_deferred_clears(&cmd);
      cmd.state.deferred_clear_flushing_at_end = false;

      assert(cmd.current_cs.cs == NULL);
      assert(mock_coalesce_count == 1);
      assert(mock_coalesce_recs[0].color_count == 3);
      assert(count_streams(&cmd, HK_CS_VDM) == 1);
      assert(count_streams(&cmd, HK_CS_CDM) == 1);
      assert(fill_count == 0 && fast_clear_count == 0);
      assert(cmd.cclear.layer_count == 3);
      assert(cmd.cclear.layers[2].value.uint32[0] == 23);
   }

   /* 3. Negative: non_att_visible entry drops to CDM fill at end of CB. */
   dev.load_hazard_frag = true;
   reset_coalesce_cmd(&cmd, &pool);
   cmd.cclear.layer_count = 0;
   {
      struct hk_image u0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 1024, 1024, VK_FORMAT_R32_UINT,
         VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1,
         1);
      u0.planes[0].layout.format = PIPE_FORMAT_R32_UINT;
      u0.planes[0].layout.depth_px = 1;
      push_deferred_clear_vdm(&cmd, &u0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R32_UINT, true);
      cmd.state.deferred_clear[0].non_att_visible = true;

      cmd.state.deferred_clear_flushing_at_end = true;
      hk_flush_deferred_clears(&cmd);
      cmd.state.deferred_clear_flushing_at_end = false;

      assert(count_streams(&cmd, HK_CS_VDM) == 0);
      assert(count_streams(&cmd, HK_CS_CDM) == 1);
      assert(fill_count == 1);
   }

   /* 4. Negative: transfer-origin clear (from_gfx == false) drops to CDM fill. */
   dev.load_hazard_frag = true;
   reset_coalesce_cmd(&cmd, &pool);
   cmd.cclear.layer_count = 0;
   {
      struct hk_image u0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 1024, 1024, VK_FORMAT_R32_UINT,
         VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1,
         1);
      u0.planes[0].layout.format = PIPE_FORMAT_R32_UINT;
      u0.planes[0].layout.depth_px = 1;
      push_deferred_clear_vdm(&cmd, &u0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R32_UINT, false);

      cmd.state.deferred_clear_flushing_at_end = true;
      hk_flush_deferred_clears(&cmd);
      cmd.state.deferred_clear_flushing_at_end = false;

      assert(count_streams(&cmd, HK_CS_VDM) == 0);
      assert(count_streams(&cmd, HK_CS_CDM) == 1);
      assert(fill_count == 1);
   }

   /* 5. Negative: without ORDERED_PARTIAL_RENDERS (load_hazard_frag == false),
    * uncompressed clear VDM still drops to CDM fill at end of CB. */
   dev.load_hazard_frag = false;
   reset_coalesce_cmd(&cmd, &pool);
   cmd.cclear.layer_count = 0;
   {
      struct hk_image u0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 1024, 1024, VK_FORMAT_R32_UINT,
         VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1,
         1);
      u0.planes[0].layout.format = PIPE_FORMAT_R32_UINT;
      u0.planes[0].layout.depth_px = 1;
      push_deferred_clear_vdm(&cmd, &u0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R32_UINT, true);

      cmd.state.deferred_clear_flushing_at_end = true;
      hk_flush_deferred_clears(&cmd);
      cmd.state.deferred_clear_flushing_at_end = false;

      assert(count_streams(&cmd, HK_CS_VDM) == 0);
      assert(count_streams(&cmd, HK_CS_CDM) == 1);
      assert(fill_count == 1);
   }

   /* 6. Non-tail kept clear VDM followed by a draw VDM stays VDM with zero
    * fills; untainted entry still registers with hk_cclear, while a tainted
    * entry (overlapping write) does not. */
   dev.load_hazard_frag = true;
   reset_coalesce_cmd(&cmd, &pool);
   cmd.cclear.layer_count = 0;
   {
      struct hk_image u0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 1024, 1024, VK_FORMAT_R32_UINT,
         VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1,
         1);
      u0.planes[0].layout.format = PIPE_FORMAT_R32_UINT;
      u0.planes[0].layout.depth_px = 1;
      push_deferred_clear_vdm(&cmd, &u0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R32_UINT, true);
      cmd.state.deferred_clear[0].value.color.uint32[0] = 29;
      struct hk_cs *draw_vdm = record_render(&cmd);
      draw_vdm->stats.cmds = 1;

      cmd.state.deferred_clear_flushing_at_end = true;
      hk_flush_deferred_clears(&cmd);
      cmd.state.deferred_clear_flushing_at_end = false;

      assert(count_streams(&cmd, HK_CS_VDM) == 2);
      assert(count_streams(&cmd, HK_CS_CDM) == 0);
      assert(fill_count == 0 && fast_clear_count == 0);
      assert(cmd.cclear.layer_count == 1);
      assert(cmd.cclear.layers[0].value.uint32[0] == 29);
   }

   dev.load_hazard_frag = true;
   reset_coalesce_cmd(&cmd, &pool);
   cmd.cclear.layer_count = 0;
   {
      struct hk_image u0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 1024, 1024, VK_FORMAT_R32_UINT,
         VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1,
         1);
      u0.planes[0].layout.format = PIPE_FORMAT_R32_UINT;
      u0.planes[0].layout.depth_px = 1;
      push_deferred_clear_vdm(&cmd, &u0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R32_UINT, true);
      cmd.state.deferred_clear[0].value.color.uint32[0] = 31;
      cmd.state.deferred_clear[0].zclear_tainted = true;
      struct hk_cs *draw_vdm = record_render(&cmd);
      draw_vdm->stats.cmds = 1;

      cmd.state.deferred_clear_flushing_at_end = true;
      hk_flush_deferred_clears(&cmd);
      cmd.state.deferred_clear_flushing_at_end = false;

      assert(count_streams(&cmd, HK_CS_VDM) == 2);
      assert(count_streams(&cmd, HK_CS_CDM) == 0);
      assert(fill_count == 0 && fast_clear_count == 0);
      assert(cmd.cclear.layer_count == 0);
   }

   /* 7. Negative: open earlier compute stream with queued immediate writes
    * stays open through deferred-clear end flush so hk_cclear refuses to note
    * the clear while the kept VDM still stays intact. */
   dev.load_hazard_frag = true;
   reset_coalesce_cmd(&cmd, &pool);
   cmd.cclear.layer_count = 0;
   {
      struct hk_cs *open_cdm = hk_cmd_buffer_get_cs(&cmd, true);
      assert(open_cdm != NULL);
      open_cdm->stats.cmds++;
      struct libagx_imm_write dummy_write = {0};
      util_dynarray_append(&open_cdm->imm_writes, dummy_write);

      struct hk_image u0 = make_clear_test_image(
         &mem, 0x10000000ULL, 0x400000ULL, 1024, 1024, VK_FORMAT_R32_UINT,
         VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1,
         1);
      u0.planes[0].layout.format = PIPE_FORMAT_R32_UINT;
      u0.planes[0].layout.depth_px = 1;
      push_deferred_clear_vdm(&cmd, &u0, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_FORMAT_R32_UINT, true);
      cmd.state.deferred_clear[0].value.color.uint32[0] = 37;

      cmd.state.deferred_clear_flushing_at_end = true;
      hk_flush_deferred_clears(&cmd);
      cmd.state.deferred_clear_flushing_at_end = false;

      assert(cmd.current_cs.cs == open_cdm);
      assert(count_streams(&cmd, HK_CS_VDM) == 1);
      assert(fill_count == 0 && fast_clear_count == 0);
      assert(cmd.cclear.layer_count == 0);
      util_dynarray_fini(&open_cdm->imm_writes);
   }

   mock_coalesce_render = false;
   reset_coalesce_cmd(&cmd, &pool);
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_empty_pass_unstored_clear_elision(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory mem = {0};
   struct hk_image rt_img = make_clear_test_image(
      &mem, 0x10000000ULL, 0x100000ULL, 128, 128, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1, 1);
   struct hk_image_view rt_view = make_clear_test_view(
      &rt_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_image z_img = make_clear_test_image(
      &mem, 0x20000000ULL, 0x100000ULL, 128, 128, VK_FORMAT_D32_SFLOAT,
      VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0,
      1, 1);
   struct hk_image_view z_view = make_clear_test_view(
      &z_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT,
      VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0);

   /* 1. Across AGX2 (G13G) and AGX3 (G17P/G17S/G18G), an ending empty pass
    * whose cleared attachments are DONT_CARE or STORE_OP_NONE drops the VDM
    * with zero fills emitted. */
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G,
   };
   const VkAttachmentStoreOp unstored_ops[] = {
      VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_NONE,
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      dev.dev.chip = chips[ci];
      for (unsigned oi = 0; oi < ARRAY_SIZE(unstored_ops); ++oi) {
         hk_sync_reset(&cmd);
         cmd.current_cs.cs = NULL;
         cmd.state.deferred_clear_count = 0;
         struct hk_cs *cs = record_render(&cmd);
         cs->g17p_pass_ends = true;
         cs->cr.process_empty_tiles = false;
         cs->cr.width = cs->cr.height = 128;
         cs->tib.nr_samples = 1;
         cmd.current_cs.gfx = cs;
         cmd.sync.pass_vdm = cs;
         cmd.state.gfx.render = (struct hk_rendering_state){
            .area = {.extent = {128, 128}},
            .layer_count = 1,
            .color_att_count = 1,
            .color_att[0] = {
               .iview = &rt_view,
               .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
               .clear = true,
               .store_op = unstored_ops[oi],
            },
            .depth_att = {
               .iview = &z_view,
               .vk_format = VK_FORMAT_D32_SFLOAT,
               .clear = true,
               .store_op = unstored_ops[oi],
            },
         };
         fill_count = fast_clear_count = 0;
         cmd.sync.in_pass = true;
         assert(hk_optimize_empty_vdm(&cmd));
         cmd.sync.in_pass = false;
         cmd.current_cs.gfx = NULL;
         assert(fill_count + fast_clear_count == 0);
         assert(cmd.state.deferred_clear_count == 0);
         assert(list_is_empty(&cmd.control_streams));
      }
   }

   /* 2. Mixed CLEAR+STORE color + CLEAR+DONT_CARE/NONE depth at pass end
    * defers color cleanly instead of aborting deferral or filling depth. */
   dev.dev.chip = AGX_CHIP_G17S;
   for (unsigned oi = 0; oi < ARRAY_SIZE(unstored_ops); ++oi) {
      hk_sync_reset(&cmd);
      cmd.current_cs.cs = NULL;
      cmd.state.deferred_clear_count = 0;
      struct hk_cs *cs = record_render(&cmd);
      cs->g17p_pass_ends = true;
      cs->cr.process_empty_tiles = true;
      cs->cr.width = cs->cr.height = 128;
      cs->tib.nr_samples = 1;
      cmd.current_cs.gfx = cs;
      cmd.sync.pass_vdm = cs;
      cmd.state.gfx.render = (struct hk_rendering_state){
         .area = {.extent = {128, 128}},
         .layer_count = 1,
         .color_att_count = 1,
         .color_att[0] = {
            .iview = &rt_view,
            .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
            .clear = true,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
         .depth_att = {
            .iview = &z_view,
            .vk_format = VK_FORMAT_D32_SFLOAT,
            .clear = true,
            .store_op = unstored_ops[oi],
         },
      };
      fill_count = fast_clear_count = 0;
      cmd.sync.in_pass = true;
      assert(!hk_optimize_empty_vdm(&cmd));
      cmd.sync.in_pass = false;
      cmd.current_cs.gfx = NULL;
      assert(fill_count + fast_clear_count == 0);
      assert(cmd.state.deferred_clear_count == 1);
      assert(cmd.state.deferred_clear[0].image == &rt_img);
      assert(cmd.state.deferred_clear[0].aspects == VK_IMAGE_ASPECT_COLOR_BIT);
      cmd.state.deferred_clear_count = 0;
      hk_drop_deferred_clear_vdm(&cmd, cs);
      list_for_each_entry_safe(struct hk_cs, it, &cmd.control_streams, node) {
         list_del(&it->node);
         hk_cs_destroy(it);
      }
   }

   /* 3. Negative controls: mid-pass split (g17p_pass_ends = false),
    * suspending pass, and DONT_CARE with resolve_mode != NONE MUST still
    * materialize the clear rather than skipping it. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      hk_sync_reset(&cmd);
      cmd.current_cs.cs = NULL;
      cmd.state.deferred_clear_count = 0;
      struct hk_cs *cs = record_render(&cmd);
      cs->g17p_pass_ends = mode != 0;
      cs->cr.process_empty_tiles = mode == 2;
      cs->cr.width = cs->cr.height = 128;
      cs->tib.nr_samples = 1;
      cmd.current_cs.gfx = cs;
      cmd.sync.pass_vdm = cs;
      cmd.state.gfx.render = (struct hk_rendering_state){
         .flags = mode == 1 ? VK_RENDERING_SUSPENDING_BIT : 0,
         .area = {.extent = {128, 128}},
         .layer_count = 1,
         .depth_att = {
            .iview = &z_view,
            .vk_format = VK_FORMAT_D32_SFLOAT,
            .clear = true,
            .store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .resolve_mode = mode == 2 ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                                      : VK_RESOLVE_MODE_NONE,
         },
      };
      fill_count = fast_clear_count = 0;
      cmd.sync.in_pass = true;
      assert(hk_optimize_empty_vdm(&cmd));
      cmd.sync.in_pass = false;
      cmd.current_cs.gfx = NULL;
      assert(fill_count == 1);
      assert(cmd.state.deferred_clear_count == 0);
      list_for_each_entry_safe(struct hk_cs, it, &cmd.control_streams, node) {
         list_del(&it->node);
         hk_cs_destroy(it);
      }
   }

   /* 4. Unchanged load+store empty pass drops immediately without closing an
    * open compute stream, and an empty successor pass absorbing a previously
    * exposed color clear while overwriting depth/stencil retires the earlier
    * lazy VDM and repairs vtx_dim_vdm_fallback cleanly. */
   dev.dev.chip = AGX_CHIP_G17S;
   rt_img.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   rt_img.planes[0].layout.depth_px = 1;
   rt_img.planes[0].layout.layer_stride_B = rt_img.planes[0].layout.size_B;
   rt_img.va_bind_tracked = true;
   rt_img.vk.usage |=
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   rt_view.vk.extent = rt_img.vk.extent;
   reset_coalesce_cmd(&cmd, &pool);
   {
      struct hk_cs *open = hk_cmd_buffer_get_cs(&cmd, true);
      open->stats.cmds++;
      struct hk_cs *cs = record_render(&cmd);
      cs->g17p_pass_begins = cs->g17p_pass_ends = true;
      cs->area_origin_zero = cs->cr.whole_attachments = true;
      cs->cr.width = cs->cr.height = 128;
      cs->cr.layers = cs->tib.nr_samples = 1;
      cs->cr.process_empty_tiles = false;
      cmd.current_cs.gfx = cmd.sync.pass_vdm = cs;
      cmd.state.gfx.render = (struct hk_rendering_state){
         .area = {.extent = {128, 128}},
         .layer_count = 1,
         .color_att_count = 1,
         .color_att[0] = {
            .iview = &rt_view,
            .vk_format = rt_img.vk.format,
            .clear = false,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      fill_count = fast_clear_count = 0;
      cmd.sync.in_pass = true;
      assert(hk_optimize_empty_vdm(&cmd));
      cmd.sync.in_pass = false;
      cmd.current_cs.gfx = cmd.sync.pass_vdm = NULL;
      assert(!fill_count && !fast_clear_count);
      assert(cmd.current_cs.cs == open);
      assert(count_streams(&cmd, HK_CS_VDM) == 0);
   }

   const VkImageAspectFlags ds =
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   struct hk_image zs = make_clear_test_image(
      &mem, 0x30000000ULL, 0x100000ULL, 128, 128, VK_FORMAT_D32_SFLOAT_S8_UINT,
      ds, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0, 1, 1);
   zs.va_bind_tracked = true;
   zs.planes[0].layout.depth_px = zs.planes[1].layout.depth_px = 1;
   struct hk_image_view zs_view = make_clear_test_view(
      &zs, VK_IMAGE_VIEW_TYPE_2D, zs.vk.format, ds, 0, 0);
   zs_view.vk.extent = zs.vk.extent;
   cmd.uploader.main.base = 0x1100000000ull;
   cmd.uploader.streams.base = 0x1200000000ull;
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&cmd);
   for (unsigned hazard = 0; hazard < 3; ++hazard) {
      reset_coalesce_cmd(&cmd, &pool);
      struct hk_cs *prior = hk_cmd_buffer_get_cs(&cmd, true);
      prior->stats.cmds++;
      hk_cmd_buffer_end_compute(&cmd);
      struct hk_cs *first = push_deferred_clear_vdm(
         &cmd, &rt_img, VK_IMAGE_ASPECT_COLOR_BIT, rt_img.vk.format, true);
      first->g17p_pass_begins = first->g17p_pass_ends = true;
      first->area_origin_zero = first->cr.whole_attachments = true;
      first->cr.width = first->cr.height = 128;
      first->cr.layers = first->tib.nr_samples = 1;
      first->cr.process_empty_tiles = true;
      first->sync.dep[HK_SYNC_CDM].cut = prior;
      cmd.state.deferred_clear[0].non_att_visible = true;
      cmd.state.deferred_clear[0].value.color.float32[0] = 1.0f;
      cmd.state.deferred_clear[1] = (struct hk_deferred_clear){
         .vdm_cs = first, .image = &zs, .format = zs.vk.format,
         .aspects = ds, .from_gfx = true, .non_att_visible = true,
         .value.depthStencil = {1.0f, 3},
      };
      cmd.state.deferred_clear_count = 2;
      const VkRenderingAttachmentInfo zs_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&zs_view),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue.depthStencil = {0.25f, 7},
      };
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = cmd.state.deferred_clear[0].value,
      };
      const VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {128, 128}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
         .pDepthAttachment = &zs_att,
         .pStencilAttachment = &zs_att,
      };
      const enum pipe_format fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
      cmd.state.gfx.render = (struct hk_rendering_state){0};
      cmd.state.gfx.render.tilebuffer = agx_build_tilebuffer_layout_resident(
         &fmt, 1, 1, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);
      cmd.state.gfx.render.cr.layers = 1;
      cmd.state.gfx.render.cr.whole_attachments = true;
      hk_g17p_bg_eot_cache_get(&cmd, &rp, false)->valid_variants = 0xf;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      hk_CmdBeginRendering(cb, &rp);
      struct hk_cs *second = cmd.current_cs.gfx;
      assert(second && cmd.state.gfx.render.lazy_clears.count == 1);
      second->sync.vtx_dim_vdm_fallback = first;
      assert(cmd.state.gfx.render.color_att[0].clear_colour[0] == fui(1.0f));
      if (hazard == 1)
         second->m5_read_img_view_bloom = hk_image_att_bloom(&rt_img.vk);
      if (hazard == 2)
         dev.image_va_alias_gen++;
      const VkRenderingEndInfoKHR end = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR,
      };
      hk_CmdEndRendering2KHR(cb, &end);
      assert(!vk_command_buffer_has_error(&cmd.vk));
      assert(hk_deferred_clears_owned_by_vdm(&cmd, second));
      assert(cmd.state.deferred_clear_count == 2);
      assert(cmd.state.deferred_clear[1].value.depthStencil.depth == 0.25f);
      assert(cmd.state.deferred_clear[1].value.depthStencil.stencil == 7);
      assert(count_streams(&cmd, HK_CS_VDM) == (hazard ? 2 : 1));
      if (!hazard) {
         assert(second->sync.dep[HK_SYNC_CDM].cut == prior);
         assert(!second->sync.vtx_dim_vdm_fallback);
         assert(cmd.state.deferred_clear[0].gfx_dep[HK_SYNC_CDM].cut == prior);
         assert(cmd.state.deferred_clear[1].gfx_dep[HK_SYNC_CDM].cut == prior);
      }
   }

   /* 5. A nonempty depth pass can have a bound colour attachment with no
    * traffic. Ending the pass must retain the layout used to record draws.
    */
   reset_coalesce_cmd(&cmd, &pool);
   {
      const VkRenderingAttachmentInfo color = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
      const VkRenderingAttachmentInfo depth = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&z_view),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {128, 128}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &color,
         .pDepthAttachment = &depth,
      };
      const enum pipe_format fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
      cmd.state.gfx.render = (struct hk_rendering_state){0};
      cmd.state.gfx.render.tilebuffer = agx_build_tilebuffer_layout_resident(
         &fmt, 1, 1, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);
      cmd.state.gfx.render.cr.layers = 1;
      cmd.state.gfx.render.cr.whole_attachments = true;
      hk_g17p_bg_eot_cache_get(&cmd, &rp, false)->valid_variants = 0xf;
      hk_CmdBeginRendering(cb, &rp);
      struct hk_cs *cs = cmd.current_cs.gfx;
      assert(cs && cs == cmd.state.gfx.render.zls_first_cs);
      const unsigned size = cs->tib.sample_size_B;
      assert(size && cs->tib.logical_format[0] == fmt);
      cs->stats.cmds++;
      cmd.state.gfx.render.g17p_zls_touched = VK_IMAGE_ASPECT_DEPTH_BIT;
      cmd.state.gfx.render.g17p_zls_written = VK_IMAGE_ASPECT_DEPTH_BIT;
      const VkRenderingEndInfoKHR end = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR,
      };
      hk_CmdEndRendering2KHR(cb, &end);
      assert(!vk_command_buffer_has_error(&cmd.vk));
      assert(cs->tib.sample_size_B == size && cs->tib.logical_format[0] == fmt);
   }
   reset_coalesce_cmd(&cmd, &pool);
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_defer_clear_subresource(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17S;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);

   struct hk_device_memory mem = {0};
   /* 1. Depth-only and stencil-only vkCmdClearDepthStencilImage on D32S8. */
   struct hk_image ds_img = make_clear_test_image(
      &mem, 0x10000000ULL, 0x100000ULL, 256, 256, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0, 1, 1);
   struct hk_image_view ds_view = make_clear_test_view(
      &ds_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0);

   const VkImageSubresourceRange d_range = {
      .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   const VkImageSubresourceRange s_range = {
      .aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   const VkClearValue d_val = {.depthStencil = {.depth = 0.25f, .stencil = 0}};
   const VkClearValue s_val = {.depthStencil = {.depth = 0.0f, .stencil = 0x7c}};
   assert(hk_defer_clear(&cmd, &ds_img, VK_IMAGE_ASPECT_DEPTH_BIT, &d_val, 1,
                         &d_range));
   assert(hk_defer_clear(&cmd, &ds_img, VK_IMAGE_ASPECT_STENCIL_BIT, &s_val, 1,
                         &s_range));
   assert(cmd.state.deferred_clear_count == 2);

   VkRenderingAttachmentInfo ds_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&ds_view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo ds_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {256, 256}},
      .layerCount = 1,
      .pDepthAttachment = &ds_att,
      .pStencilAttachment = &ds_att,
   };
   VkRenderingInfo copy;
   VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
   const VkRenderingInfo *taken =
      hk_take_deferred_clears(&cmd, &ds_rp, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(taken->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pDepthAttachment->clearValue.depthStencil.depth == 0.25f);
   assert(taken->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pStencilAttachment->clearValue.depthStencil.stencil == 0x7c);
   assert(cmd.state.deferred_clear_count == 0);

   /* A combined DEPTH|STENCIL clear after separate DEPTH and STENCIL clears
    * must drop both prior entries instead of leaving the stale stencil entry
    * behind it. */
   const VkImageSubresourceRange ds_range = {
      .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   const VkClearValue ds_val2 = {.depthStencil = {.depth = 0.75f, .stencil = 0x3a}};
   assert(hk_defer_clear(&cmd, &ds_img, VK_IMAGE_ASPECT_DEPTH_BIT, &d_val, 1,
                         &d_range));
   assert(hk_defer_clear(&cmd, &ds_img, VK_IMAGE_ASPECT_STENCIL_BIT, &s_val, 1,
                         &s_range));
   assert(cmd.state.deferred_clear_count == 2);
   assert(hk_defer_clear(&cmd, &ds_img,
                         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                         &ds_val2, 1, &ds_range));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].aspects ==
          (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
   assert(cmd.state.deferred_clear[0].value.depthStencil.depth == 0.75f);
   assert(cmd.state.deferred_clear[0].value.depthStencil.stencil == 0x3a);

   taken =
      hk_take_deferred_clears(&cmd, &ds_rp, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(taken->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pDepthAttachment->clearValue.depthStencil.depth == 0.75f);
   assert(taken->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pStencilAttachment->clearValue.depthStencil.stencil == 0x3a);
   assert(cmd.state.deferred_clear_count == 0);

   /* 2. Single-mip clear of a mipmapped render target absorbs only on its mip. */
   struct hk_image mip_img = make_clear_test_image(
      &mem, 0x20000000ULL, 0x100000ULL, 256, 256, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 5, 1);
   struct hk_image_view mip1_view = make_clear_test_view(
      &mip_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 1, 0);
   struct hk_image_view mip2_view = make_clear_test_view(
      &mip_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 2, 0);
   const VkImageSubresourceRange mip2_range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 2,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   const VkClearValue col_val = {.color = {.float32 = {0.5f, 0.25f, 0.75f, 1.0f}}};
   assert(hk_defer_clear(&cmd, &mip_img, VK_IMAGE_ASPECT_COLOR_BIT, &col_val, 1,
                         &mip2_range));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].base_mip_level == 2);

   VkRenderingAttachmentInfo mip_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&mip1_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo mip_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {128, 128}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &mip_att,
   };
   assert(hk_take_deferred_clears(&cmd, &mip_rp, &copy, copy_col, &copy_z,
                                  &copy_s) == &mip_rp);
   assert(cmd.state.deferred_clear_count == 1);

   mip_att.imageView = hk_image_view_to_handle(&mip2_view);
   mip_rp.renderArea.extent = (VkExtent2D){64, 64};
   taken = hk_take_deferred_clears(&cmd, &mip_rp, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pColorAttachments[0].clearValue.color.float32[0] == 0.5f);
   assert(cmd.state.deferred_clear_count == 0);

   /* 3. Single-layer clear of a 6-layer array/cubemap absorbs on its layer. */
   struct hk_image arr_img = make_clear_test_image(
      &mem, 0x30000000ULL, 0x600000ULL, 128, 128, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, 1, 6);
   struct hk_image_view layer0_view = make_clear_test_view(
      &arr_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_image_view layer3_view = make_clear_test_view(
      &arr_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 3);
   const VkImageSubresourceRange layer3_range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 3,
      .layerCount = 1,
   };
   assert(hk_defer_clear(&cmd, &arr_img, VK_IMAGE_ASPECT_COLOR_BIT, &col_val, 1,
                         &layer3_range));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].base_array_layer == 3);

   VkRenderingAttachmentInfo arr_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&layer0_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo arr_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {128, 128}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &arr_att,
   };
   assert(hk_take_deferred_clears(&cmd, &arr_rp, &copy, copy_col, &copy_z,
                                  &copy_s) == &arr_rp);
   arr_att.imageView = hk_image_view_to_handle(&layer3_view);
   taken = hk_take_deferred_clears(&cmd, &arr_rp, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(cmd.state.deferred_clear_count == 0);

   /* 4. Multi-mip, multi-layer, and 3D clears remain rejected. */
   VkImageSubresourceRange multi_mip = mip2_range;
   multi_mip.levelCount = 2;
   assert(!hk_defer_clear(&cmd, &mip_img, VK_IMAGE_ASPECT_COLOR_BIT, &col_val,
                          1, &multi_mip));
   VkImageSubresourceRange multi_layer = layer3_range;
   multi_layer.layerCount = 2;
   assert(!hk_defer_clear(&cmd, &arr_img, VK_IMAGE_ASPECT_COLOR_BIT, &col_val,
                          1, &multi_layer));
   struct hk_image vol_img = mip_img;
   vol_img.vk.image_type = VK_IMAGE_TYPE_3D;
   vol_img.vk.extent.depth = 4;
   assert(!hk_defer_clear(&cmd, &vol_img, VK_IMAGE_ASPECT_COLOR_BIT, &col_val,
                          1, &mip2_range));

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
}

static void
test_msaa_deferred_clear_and_resolve_absorption(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory mem = {0};
   struct hk_image ms_img = make_clear_test_image(
      &mem, 0x10000000ULL, 0x400000ULL, 256, 256, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1, 1);
   ms_img.vk.samples = VK_SAMPLE_COUNT_4_BIT;
   ms_img.planes[0].layout.sample_count_sa = 4;
   ms_img.va_bind_tracked = true;
   struct hk_image_view ms_view = make_clear_test_view(
      &ms_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   struct hk_image res_img = make_clear_test_image(
      &mem, 0x20000000ULL, 0x100000ULL, 256, 256, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1, 1);
   struct hk_image_view res_view = make_clear_test_view(
      &res_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   struct hk_image alias_res_img = make_clear_test_image(
      &mem, 0x10000000ULL, 0x100000ULL, 256, 256, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view alias_res_view = make_clear_test_view(
      &alias_res_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   /* 1. Empty 4x MSAA clear-only VDM defers with keep_vdm=true, then absorbs
    * into a LOAD + DONT_CARE + RESOLVE pass and drops the clear VDM. */
   hk_sync_reset(&cmd);
   struct hk_cs *ms_clear = record_render(&cmd);
   ms_clear->g17p_pass_ends = true;
   ms_clear->cr.process_empty_tiles = true;
   ms_clear->cr.width = ms_clear->cr.height = 256;
   ms_clear->tib.nr_samples = 4;
   cmd.current_cs.gfx = ms_clear;
   cmd.sync.pass_vdm = ms_clear;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.extent = {256, 256}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &ms_view,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .clear_colour = {fui(0.125f), fui(0.25f), fui(0.5f), fui(1.0f)},
      },
   };
   fill_count = fast_clear_count = 0;
   cmd.sync.in_pass = true;
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.sync.in_pass = false;
   cmd.current_cs.gfx = NULL;
   assert(fill_count + fast_clear_count == 0);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == ms_clear);

   VkRenderingAttachmentInfo ms_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&ms_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
      .resolveImageView = hk_image_view_to_handle(&res_view),
      .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
   };
   VkRenderingInfo ms_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {256, 256}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ms_att,
   };
   VkRenderingInfo copy;
   VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
   const VkRenderingInfo *taken =
      hk_take_deferred_clears(&cmd, &ms_rp, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pColorAttachments[0].clearValue.color.float32[0] == 0.125f);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* 2. Under VK_IMAGE_LAYOUT_GENERAL, LOAD + DONT_CARE + RESOLVE marks
    * lazy_out.any_store so EndRendering requires process_empty_tiles before
    * dropping the kept clear VDM. */
   ms_clear = record_render(&cmd);
   ms_clear->g17p_pass_ends = true;
   ms_clear->cr.process_empty_tiles = true;
   ms_clear->cr.width = ms_clear->cr.height = 256;
   ms_clear->tib.nr_samples = 4;
   cmd.current_cs.gfx = ms_clear;
   cmd.sync.pass_vdm = ms_clear;
   cmd.sync.in_pass = true;
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.sync.in_pass = false;
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);

   ms_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   struct hk_lazy_clear_vdm_list lazy_out = {0};
   taken = hk_take_deferred_clears_ex(&cmd, &ms_rp, &copy, copy_col, &copy_z,
                                      &copy_s, &lazy_out);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(cmd.state.deferred_clear_count == 0);
   assert(lazy_out.count == 1 && lazy_out.vdms[0] == ms_clear);
   assert(lazy_out.any_store);
   hk_drop_deferred_clear_vdm(&cmd, ms_clear);

   /* 3. Negative control: if resolveImageView aliases the cleared MSAA image,
    * the clear is NOT dropped eagerly or lazily. */
   ms_clear = record_render(&cmd);
   ms_clear->g17p_pass_ends = true;
   ms_clear->cr.process_empty_tiles = true;
   ms_clear->cr.width = ms_clear->cr.height = 256;
   ms_clear->tib.nr_samples = 4;
   cmd.current_cs.gfx = ms_clear;
   cmd.sync.pass_vdm = ms_clear;
   cmd.sync.in_pass = true;
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.sync.in_pass = false;
   cmd.current_cs.gfx = NULL;

   ms_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   ms_att.resolveImageView = hk_image_view_to_handle(&alias_res_view);
   taken = hk_take_deferred_clears_ex(&cmd, &ms_rp, &copy, copy_col, &copy_z,
                                      &copy_s, &lazy_out);
   assert(taken == &copy);
   assert(cmd.state.deferred_clear_count == 1);
   assert(lazy_out.count == 0);

   /* 4. Unabsorbed 4x MSAA clear VDM stays a VDM render when flushed (never
    * degrades to CDM fills). */
   fill_count = fast_clear_count = 0;
   hk_flush_deferred_clears(&cmd);
   assert(fill_count + fast_clear_count == 0);
   assert(cmd.state.deferred_clear_count == 0);
   assert(!list_is_empty(&cmd.control_streams));
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) ==
          ms_clear);
   list_for_each_entry_safe(struct hk_cs, it, &cmd.control_streams, node) {
      list_del(&it->node);
      hk_cs_destroy(it);
   }

   /* 5. Direct vkCmdClear*Image (hk_defer_clear) stays 1x-only (Vulkan forbids
    * CmdClear*Image on multisample images), while 2x MSAA depth clear-only VDM
    * defers and absorbs into a LOAD + DONT_CARE + RESOLVE depth pass and sets
    * lazy_out.zls_store_aspects under VK_IMAGE_LAYOUT_GENERAL. */
   const VkImageSubresourceRange ms_range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   const VkClearValue ms_val = {.color = {.float32 = {0.75f, 0.5f, 0.25f, 1.0f}}};
   assert(!hk_defer_clear(&cmd, &ms_img, VK_IMAGE_ASPECT_COLOR_BIT, &ms_val, 1,
                          &ms_range));
   assert(cmd.state.deferred_clear_count == 0);

   struct hk_image ms_z_img = make_clear_test_image(
      &mem, 0x30000000ULL, 0x200000ULL, 256, 256, VK_FORMAT_D32_SFLOAT,
      VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0,
      1, 1);
   ms_z_img.vk.samples = VK_SAMPLE_COUNT_2_BIT;
   ms_z_img.planes[0].layout.sample_count_sa = 2;
   ms_z_img.va_bind_tracked = true;
   struct hk_image_view ms_z_view = make_clear_test_view(
      &ms_z_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT,
      VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0);
   struct hk_image res_z_img = make_clear_test_image(
      &mem, 0x40000000ULL, 0x100000ULL, 256, 256, VK_FORMAT_D32_SFLOAT,
      VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0,
      1, 1);
   struct hk_image_view res_z_view = make_clear_test_view(
      &res_z_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT,
      VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0);

   struct hk_cs *ms_z_clear = record_render(&cmd);
   ms_z_clear->g17p_pass_ends = true;
   ms_z_clear->cr.process_empty_tiles = true;
   ms_z_clear->cr.width = ms_z_clear->cr.height = 256;
   ms_z_clear->tib.nr_samples = 2;
   cmd.current_cs.gfx = ms_z_clear;
   cmd.sync.pass_vdm = ms_z_clear;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.extent = {256, 256}},
      .layer_count = 1,
      .depth_att = {
         .iview = &ms_z_view,
         .vk_format = VK_FORMAT_D32_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .clear_colour = {fui(0.5f), 0, 0, 0},
      },
   };
   cmd.sync.in_pass = true;
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.sync.in_pass = false;
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == ms_z_clear);

   VkRenderingAttachmentInfo ms_z_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&ms_z_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      .resolveImageView = hk_image_view_to_handle(&res_z_view),
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
   };
   VkRenderingInfo ms_z_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {256, 256}},
      .layerCount = 1,
      .pDepthAttachment = &ms_z_att,
   };
   taken = hk_take_deferred_clears_ex(&cmd, &ms_z_rp, &copy, copy_col, &copy_z,
                                      &copy_s, &lazy_out);
   assert(taken == &copy);
   assert(taken->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pDepthAttachment->clearValue.depthStencil.depth == 0.5f);
   assert(cmd.state.deferred_clear_count == 0);
   assert(lazy_out.count == 1 && lazy_out.vdms[0] == ms_z_clear);
   assert(lazy_out.any_store);
   assert(lazy_out.zls_store_aspects == VK_IMAGE_ASPECT_DEPTH_BIT);
   hk_drop_deferred_clear_vdm(&cmd, ms_z_clear);

   /* Restore color render state for step 6. */
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.extent = {256, 256}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &ms_view,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .clear_colour = {fui(0.125f), fui(0.25f), fui(0.5f), fui(1.0f)},
      },
   };

   /* 6. Empty MSAA clear-only pass with direct resolve MUST NOT defer. */
   ms_clear = record_render(&cmd);
   ms_clear->g17p_pass_ends = true;
   ms_clear->cr.process_empty_tiles = true;
   ms_clear->cr.width = ms_clear->cr.height = 256;
   ms_clear->tib.nr_samples = 4;
   cmd.current_cs.gfx = ms_clear;
   cmd.sync.pass_vdm = ms_clear;
   cmd.state.gfx.render.g17p_direct_color_resolve = true;
   cmd.state.gfx.render.color_att[0].resolve_mode = VK_RESOLVE_MODE_AVERAGE_BIT;
   cmd.sync.in_pass = true;
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.sync.in_pass = false;
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 0);

   list_for_each_entry_safe(struct hk_cs, it, &cmd.control_streams, node) {
      list_del(&it->node);
      hk_cs_destroy(it);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

/* Pass 1 draws and carries an end timestamp. Pass 2 keeps its depth attachment
 * and defers its unwritten colour attachment, so it continues pass 1's render
 * stream until something writes that colour. A dispatch with no barrier comes
 * first: only an ALL_COMMANDS timestamp orders anything after it.
 *
 * With unordered_copy, a copy with no barrier follows the dispatch, and the
 * draw in pass 2 that writes the colour is the first to read it.
 *
 * pass1_copies end timestamps of pass 1 are pending copies when pass 2 begins,
 * and pass 2 writes pass2_stamps timestamps before the colour is written.
 */
static void
test_deferred_color_restore(bool unordered_copy, unsigned pass1_copies,
                            unsigned pass2_stamps)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   /* Only the native AGX3 chips track copies with no barrier. */
   dev.dev.chip = unordered_copy ? AGX_CHIP_G16G : AGX_CHIP_G17S;

   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   static uint8_t vdm_buf[16 * 1024];
   static uint8_t usc_buf[16 * 1024];
   cmd.uploader.main.base = 0x1100000000ull;
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.base = 0x1200000000ull;
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   /* The native AGX3 chips keep nested VDM state in a low window, and the
    * scissor and depth bias arrays in the USC window.
    */
   list_inithead(&cmd.vdm_allocations);
   cmd.uploader.vdm.base = AGX_G17P_VDM_USER_BASE + 0x200000;
   cmd.uploader.vdm.map = vdm_buf;
   cmd.uploader.vdm.capacity = sizeof(vdm_buf);
   cmd.uploader.usc.base = AGX_G17P_USC_WINDOW_BASE;
   cmd.uploader.usc.map = usc_buf;
   cmd.uploader.usc.capacity = sizeof(usc_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&cmd);

   struct hk_device_memory local_mem = {0};
   struct hk_image color_img[2];
   struct hk_image_view color_view[2];
   for (unsigned i = 0; i < ARRAY_SIZE(color_img); ++i) {
      color_img[i] = make_clear_test_image(
         &local_mem, 0x10000000ull * (i + 1), 0x400000, 512, 512,
         VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1, 1);
      color_view[i] = make_clear_test_view(&color_img[i], VK_IMAGE_VIEW_TYPE_2D,
                                           VK_FORMAT_R16G16B16A16_SFLOAT,
                                           VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   }
   struct hk_image depth_img = make_clear_test_image(
      &local_mem, 0x30000000, 0x400000, 512, 512, VK_FORMAT_D32_SFLOAT,
      VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0,
      1, 1);
   depth_img.planes[0].layout.depth_px = 1;
   struct hk_image_view depth_view = make_clear_test_view(
      &depth_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT,
      VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0);

   const VkRenderingAttachmentInfo depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&depth_view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingAttachmentInfo color_att[2];
   VkRenderingInfo pass[2];
   for (unsigned i = 0; i < ARRAY_SIZE(pass); ++i) {
      color_att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&color_view[i]),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      pass[i] = (VkRenderingInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {512, 512}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &color_att[i],
         .pDepthAttachment = &depth_att,
      };

      /* Synthetic tile programs, so that no shader is compiled. The layout is
       * part of their key, and has to be the one hk_tilebuffer_layout() picks
       * for the chip.
       */
      const enum pipe_format format = PIPE_FORMAT_R16G16B16A16_FLOAT;
      cmd.state.gfx.render.tilebuffer =
         unordered_copy
            ? agx_build_tilebuffer_layout_with_limits_resident(
                 &format, 1, 1, false, AGX_G17P_MAX_BYTES_PER_SAMPLE,
                 AGX_NATIVE_TILE_BUFFER_BYTES, 2048, 0)
            : agx_build_tilebuffer_layout_resident(
                 &format, 1, 1, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048,
                 0);
      cmd.state.gfx.render.cr.layers = 1;
      cmd.state.gfx.render.cr.whole_attachments = true;
      hk_g17p_bg_eot_cache_get(&cmd, &pass[i], false)->valid_variants = 0xf;
   }

   struct hk_cs *dispatch = hk_cmd_buffer_get_cs(&cmd, true);
   assert(dispatch);
   dispatch->stats.cmds++;
   hk_cmd_buffer_end_compute(&cmd);

   struct hk_cs *copy_cs = NULL;
   const uint64_t copy_dst = 0x40000000, copy_size = 0x1000;
   if (unordered_copy) {
      hk_sync_xfer_begin_dst(&cmd, copy_dst, copy_dst + copy_size, false);
      copy_cs = hk_cmd_buffer_get_cs(&cmd, true);
      assert(copy_cs && copy_cs != dispatch);
      copy_cs->stats.cmds++;
      hk_sync_xfer_end(&cmd);
      assert(hk_sync_xfer_pending(&cmd.sync));
   }

   hk_CmdBeginRendering(cb, &pass[0]);
   struct hk_cs *first = cmd.current_cs.gfx;
   assert(first && !vk_command_buffer_has_error(&cmd.vk));
   if (unordered_copy) {
      /* The draw in pass 1 reads other memory, so it does not wait. */
      cmd.state.gfx.bound_vb_mask = 0x1;
      cmd.state.gfx.vb[0].addr = copy_dst + copy_size;
      cmd.state.gfx.vb[0].range = copy_size;
      cmd.state.gfx.vertex_buffer_generation++;
      hk_xfer_check_draw_slow(&cmd, 0, 0);
      assert(hk_sync_xfer_pending(&cmd.sync));
   }
   first->stats.cmds++;
   cmd.state.gfx.render.color_written = 0x1;
   struct agx_timestamp_req stamp[2 + HK_SYNC_STAMP_COPIES];
   assert(1 + pass1_copies + pass2_stamps <= ARRAY_SIZE(stamp));
   for (unsigned i = 0; i < ARRAY_SIZE(stamp); ++i) {
      stamp[i] = (struct agx_timestamp_req){
         .addr = 0x1000 + i * 8,
         .handle = 1,
         .offset_B = i * 8,
      };
   }
   unsigned stamps = 0;
   for (unsigned i = 0; i < 1 + pass1_copies; ++i) {
      hk_sync_write_timestamp(&cmd,
                              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                              stamp[stamps++]);
   }
   const VkRenderingEndInfoKHR end = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR,
   };
   hk_CmdEndRendering2KHR(cb, &end);
   assert(first->timestamp.end.handle == stamp[0].handle);
   assert(first->sync.dep[HK_SYNC_CDM].cut == NULL);

   hk_CmdBeginRendering(cb, &pass[1]);
   assert(cmd.current_cs.gfx == first);
   assert(cmd.state.gfx.render.deferred_color_mask == 0x1);
   assert(cmd.sync.stamp_copy_count == pass1_copies);

   /* The render has an end stamp already: these are pending copies of it, and
    * the render has to wait for the dispatch. A full batch launches, and the
    * count starts again.
    */
   for (unsigned i = 0; i < pass2_stamps; ++i) {
      hk_sync_write_timestamp(&cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                              stamp[stamps++]);
   }
   const unsigned copies = pass1_copies + pass2_stamps;
   const unsigned pending =
      copies > HK_SYNC_STAMP_COPIES ? copies - HK_SYNC_STAMP_COPIES : copies;
   assert(cmd.sync.stamp_copy_count == pending);
   if (pass2_stamps)
      assert(first->sync.dep[HK_SYNC_CDM].cut == dispatch);

   if (unordered_copy) {
      /* As hk_draw_impl() does before it writes the colour. */
      cmd.state.gfx.vb[0].addr = copy_dst;
      cmd.state.gfx.vertex_buffer_generation++;
      hk_xfer_check_draw_slow(&cmd, 0, 0);
      assert(!hk_sync_xfer_pending(&cmd.sync));
      assert(first->sync.dep[HK_SYNC_CDM].cut == copy_cs);
   }

   /* The first command that writes the colour gives pass 2 its own stream. */
   hk_m5_materialize_deferred_colors(&cmd, NULL);
   assert(!vk_command_buffer_has_error(&cmd.vk));
   struct hk_cs *second = cmd.current_cs.gfx;
   assert(second && second != first);
   assert(cmd.state.gfx.render.deferred_color_mask == 0);

   if (pass2_stamps) {
      assert(first->sync.dep[HK_SYNC_CDM].cut == dispatch);
      assert(second->sync.dep[HK_SYNC_VDM].cut == first);

      /* The last copy is still pending, and launches after the render. */
      assert(cmd.sync.stamp_copy_count == pending);
      const struct hk_stamp_copy *copy = &cmd.sync.stamp_copies[pending - 1];
      assert(copy->src.addr == stamp[0].addr);
      assert(copy->dst.addr == stamp[stamps - 1].addr);
      hk_sync_flush_stamp_copies(&cmd);
      assert(!vk_command_buffer_has_error(&cmd.vk));
      assert(cmd.sync.stamp_copy_count == 0);
      struct hk_cs *launch =
         list_last_entry(&cmd.control_streams, struct hk_cs, node);
      assert(launch->type == HK_CS_CDM && launch != dispatch);
      assert(launch->sync.dep[HK_SYNC_VDM].cut);
      assert(launch->sync.dep[HK_SYNC_VDM].cut->sync.seq >= first->sync.seq);
   } else {
      /* With no timestamp the first render is restored, with no new wait. */
      assert(!first->m5_continued_pass);
      assert(first->sync.dep[HK_SYNC_CDM].cut == NULL);
      assert(first->sync.dep_ta[HK_SYNC_CDM].cut == NULL);

      /* The second one waits for the copy, if any, in both halves. */
      assert(second->sync.dep[HK_SYNC_CDM].cut == copy_cs);
      assert(second->sync.dep_ta[HK_SYNC_CDM].cut == copy_cs);
   }

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_carry_non_att_visible_deferred_clears(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};
   struct hk_image img_a = make_clear_test_image(
      &local_mem, 0x20000000ULL, 0x1000000ULL, 512, 512,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   img_a.va_bind_tracked = true;
   img_a.has_va_alias = 0;
   struct hk_image_view view_a = make_clear_test_view(
      &img_a, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   struct hk_image img_b = make_clear_test_image(
      &local_mem, 0x30000000ULL, 0x1000000ULL, 512, 512,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   img_b.va_bind_tracked = true;
   img_b.has_va_alias = 0;
   struct hk_image_view view_b = make_clear_test_view(
      &img_b, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   struct hk_image img_c = make_clear_test_image(
      &local_mem, 0x40000000ULL, 0x1000000ULL, 512, 512,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   img_c.va_bind_tracked = true;
   img_c.has_va_alias = 0;
   struct hk_image_view view_c = make_clear_test_view(
      &img_c, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   VkRenderingAttachmentInfo att_c = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&view_c),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo rp_c = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {512, 512}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att_c,
   };

   /* 1. Multi-RT kept VDM clearing img_a + img_b, img_a marked non_att_visible:
    * carried across disjoint rp_c when caller opts in; default NULL wrapper
    * still flushes conservatively. */
   struct hk_cs *vdm_ab = record_render(&cmd);
   vdm_ab->g17p_pass_ends = true;
   vdm_ab->cr.width = 512;
   vdm_ab->cr.height = 512;
   vdm_ab->tib.nr_samples = 1;
   cmd.current_cs.gfx = vdm_ab;
   cmd.sync.pass_vdm = vdm_ab;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {512, 512}},
      .layer_count = 1,
      .color_att_count = 2,
      .color_att[0] = {
         .iview = &view_a,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
      .color_att[1] = {
         .iview = &view_b,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 2);
   cmd.state.deferred_clear[0].non_att_visible = true;
   cmd.state.deferred_clear[1].non_att_visible = false;

   bool carried = false;
   assert(!hk_flush_deferred_clears_for_render_ex(&cmd, &rp_c, &carried, true));
   assert(carried);
   assert(cmd.state.deferred_clear_count == 2);

   /* Empty pass (empty_carry_pass == true) preserves both entries. */
   struct hk_cs *pass_c = record_render(&cmd);
   cmd.state.gfx.render.carry_non_att_clear_active = true;
   cmd.state.gfx.render.carry_non_att_clear_cs = pass_c;
   cmd.state.gfx.render.carry_non_att_clear_next_seq = cmd.sync.next_seq;
   cmd.state.gfx.render.carry_non_att_clear_alias_gen = dev.image_va_alias_gen;
   hk_finish_carried_non_att_deferred_clears(&cmd, pass_c, false, false, true);
   assert(cmd.state.deferred_clear_count == 2);

   /* Drawing pass that does NOT read img_a preserves both entries. */
   pass_c->stats.cmds = 1;
   pass_c->m5_read_img_view_bloom = 0;
   cmd.state.gfx.render.carry_non_att_clear_active = true;
   cmd.state.gfx.render.carry_non_att_clear_cs = pass_c;
   cmd.state.gfx.render.carry_non_att_clear_next_seq = cmd.sync.next_seq;
   cmd.state.gfx.render.carry_non_att_clear_alias_gen = dev.image_va_alias_gen;
   hk_finish_carried_non_att_deferred_clears(&cmd, pass_c, false, false, false);
   assert(cmd.state.deferred_clear_count == 2);

   /* Drawing pass whose read bloom hits img_a evicts BOTH img_a and its
    * unexposed sibling img_b sharing vdm_ab, while keeping vdm_ab intact! */
   pass_c->m5_read_img_view_bloom = hk_image_att_bloom_cmd(&cmd, &img_a.vk);
   assert(pass_c->m5_read_img_view_bloom != 0);
   cmd.state.gfx.render.carry_non_att_clear_active = true;
   cmd.state.gfx.render.carry_non_att_clear_cs = pass_c;
   cmd.state.gfx.render.carry_non_att_clear_next_seq = cmd.sync.next_seq;
   cmd.state.gfx.render.carry_non_att_clear_alias_gen = dev.image_va_alias_gen;
   hk_finish_carried_non_att_deferred_clears(&cmd, pass_c, false, false, false);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == vdm_ab);

   /* 2. Fail-closed checks: alias_gen bump, UINT64_MAX bloom, shader mem write,
    * and has_va_alias all evict carried non_att_visible entries safely. */
   for (unsigned fail_case = 0; fail_case < 5; ++fail_case) {
      cmd.state.deferred_clear_count = 1;
      cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
         .image = &img_a,
         .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
         .vdm_cs = vdm_ab,
         .from_gfx = true,
         .non_att_visible = true,
      };
      pass_c->stats.cmds = 1;
      pass_c->m5_read_img_view_bloom = 0;
      pass_c->m5_shader_writes_memory = (fail_case == 0);
      pass_c->m5_continued_pass = (fail_case == 1);
      if (fail_case == 2)
         pass_c->m5_read_img_view_bloom = UINT64_MAX;
      img_a.has_va_alias = (fail_case == 3) ? 1 : 0;

      cmd.state.gfx.render.carry_non_att_clear_active = true;
      cmd.state.gfx.render.carry_non_att_clear_cs = pass_c;
      cmd.state.gfx.render.carry_non_att_clear_next_seq = cmd.sync.next_seq;
      cmd.state.gfx.render.carry_non_att_clear_alias_gen =
         dev.image_va_alias_gen - (fail_case == 4 ? 1 : 0);
      hk_finish_carried_non_att_deferred_clears(&cmd, pass_c, false, false,
                                                false);
      assert(cmd.state.deferred_clear_count == 0);
   }
   pass_c->m5_shader_writes_memory = false;
   pass_c->m5_continued_pass = false;
   img_a.has_va_alias = 0;

   /* 3. Secondary CB passes MAY carry non_att_visible kept VDMs; SUSPENDING
    * passes and ALIAS_BIT images must NOT be carried. */
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &img_a,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = vdm_ab,
      .from_gfx = true,
      .non_att_visible = true,
   };
   VkRenderingInfo rp_sec = rp_c;
   rp_sec.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
   carried = false;
   hk_flush_deferred_clears_for_render_ex(&cmd, &rp_sec, &carried, true);
   assert(carried);
   assert(cmd.state.deferred_clear_count == 1);

   VkRenderingInfo rp_susp = rp_c;
   rp_susp.flags = VK_RENDERING_SUSPENDING_BIT;
   carried = true;
   hk_flush_deferred_clears_for_render_ex(&cmd, &rp_susp, &carried, true);
   assert(!carried);
   assert(cmd.state.deferred_clear_count == 0);

   img_a.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &img_a,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = vdm_ab,
      .from_gfx = true,
      .non_att_visible = true,
   };
   carried = true;
   hk_flush_deferred_clears_for_render_ex(&cmd, &rp_c, &carried, true);
   assert(!carried);
   assert(cmd.state.deferred_clear_count == 0);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_in_place_coalesce_vdm_run(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};
   struct hk_image imgs[4];
   for (unsigned i = 0; i < 4; ++i) {
      imgs[i] = make_clear_test_image(
         &local_mem, 0x20000000ULL + (uint64_t)i * 0x10000000ULL, 0x1000000ULL,
         i == 0 ? 256 : 512, i == 0 ? 256 : 512,
         VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
         1, 1);
      imgs[i].va_bind_tracked = true;
      imgs[i].has_va_alias = 0;
   }

   /* 1. Non-tail in-place coalescing with trimming ([v0(256), v1(512), v2(512)]
    * before drawing passes d -> d2):
    * - v0 is trimmed (different extent) and stays before the coalesced VDM
    * - [v1, v2] coalesce in-place between v0 and d with monotonic seq
    * - sync_pass_records stays monotonically ordered (no O(n^2) fallback)
    * - fragment-only dep on prev stays fragment-only (dep_ta[VDM].cut == NULL)
    * - d's wait on v2 is upgraded to the coalesced VDM
    * - d2's USC-inval elision (anchored on d) stays elided
    * - render_pack.tail_open stays synchronized and tracked cclear layers survive. */
   struct hk_cs *prev = record_render(&cmd);
   prev->stats.cmds = 1;
   struct hk_cs *v0 = record_render(&cmd);
   struct hk_cs *v1 = record_render(&cmd);
   struct hk_cs *v2 = record_render(&cmd);
   v1->sync.dep[HK_SYNC_VDM].cut = prev;
   v1->sync.dep_ta[HK_SYNC_VDM].cut = NULL;
   struct hk_cs *d = record_render(&cmd);
   d->stats.cmds = 1;
   d->sync.dep[HK_SYNC_VDM].cut = v2;
   struct hk_cs *d2 = record_render(&cmd);
   d2->stats.cmds = 1;
   d2->sync.dep[HK_SYNC_VDM].cut = d;
   d2->sync.usc_inval_elided = true;
   d2->sync.usc_inval_anchor = d;
   cmd.sync.has_usc_inval_elided = true;
   /* Populate pass records so in-place record splicing is exercised. */
   struct hk_cs *rec_cs[6] = {prev, v0, v1, v2, d, d2};
   for (unsigned i = 0; i < ARRAY_SIZE(rec_cs); ++i) {
      struct hk_sync_pass_record rec = {
         .first = rec_cs[i],
         .last = rec_cs[i],
      };
      util_dynarray_append(&cmd.sync_pass_records, rec);
   }
   cmd.sync_pass_records_monotonic = true;

   cmd.render_pack.tail_open = true;
   cmd.render_pack.tail_stream = d2;
   cmd.render_pack.tail_seq = d2->sync.seq;
   cmd.render_pack.tail_next_seq = cmd.sync.next_seq;
   cmd.render_pack.tail_epoch = cmd.sync.epoch;
   cmd.cclear.layer_count = 1;

   cmd.state.evicted_carry_clear_count = 3;
   for (unsigned i = 0; i < 3; ++i) {
      cmd.state.evicted_carry_clears[i] = (struct hk_deferred_clear){
         .image = &imgs[i],
         .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
         .vdm_cs = i == 0 ? v0 : (i == 1 ? v1 : v2),
         .from_gfx = true,
         .non_att_visible = true,
      };
   }

   /* 1a. Verify blocked-then-drained queue (stamp_copy_count > 0 holds the
    * evicted queue intact until stamp copies are flushed). */
   cmd.sync.stamp_copy_count = 1;
   mock_coalesce_render = true;
   mock_coalesce_fail_at = -1;
   mock_coalesce_count = 0;
   hk_coalesce_evicted_deferred_clears(&cmd, "unit test blocked");
   assert(mock_coalesce_count == 0);
   assert(cmd.state.evicted_carry_clear_count == 3);
   cmd.sync.stamp_copy_count = 0;

   hk_coalesce_evicted_deferred_clears(&cmd, "unit test trim");
   mock_coalesce_render = false;

   assert(cmd.state.evicted_carry_clear_count == 0);
   assert(mock_coalesce_count == 1);
   struct hk_cs *merged = mock_coalesce_recs[0].cs;
   assert(merged != NULL);

   /* Verify exact stream order: prev -> v0 -> merged -> d -> d2, monotonic seqs. */
   struct hk_cs *ordered[8];
   unsigned n = 0;
   list_for_each_entry(struct hk_cs, it, &cmd.control_streams, node)
      ordered[n++] = it;
   assert(n == 5);
   assert(ordered[0] == prev && ordered[1] == v0 && ordered[2] == merged &&
          ordered[3] == d && ordered[4] == d2);
   assert(prev->sync.seq < v0->sync.seq && v0->sync.seq < merged->sync.seq &&
          merged->sync.seq < d->sync.seq && d->sync.seq < d2->sync.seq);
   assert(cmd.sync_pass_records_monotonic);
   uint32_t prev_rec_seq = 0;
   util_dynarray_foreach(&cmd.sync_pass_records, struct hk_sync_pass_record, r) {
      if (!r->last)
         continue;
      assert(r->last->sync.seq >= prev_rec_seq);
      prev_rec_seq = r->last->sync.seq;
   }
   assert(merged->sync.dep[HK_SYNC_VDM].cut == prev);
   assert(merged->sync.dep_ta[HK_SYNC_VDM].cut == NULL);
   assert(d->sync.dep[HK_SYNC_VDM].cut == merged);
   assert(d2->sync.usc_inval_elided && d2->sync.usc_inval_anchor == d);
   assert(cmd.sync.last_any[HK_SYNC_VDM] == d2);
   assert(cmd.render_pack.tail_open && cmd.render_pack.tail_stream == d2);
   assert(cmd.render_pack.tail_next_seq == cmd.sync.next_seq);
   assert(cmd.render_pack.tail_epoch == cmd.sync.epoch);
   assert(cmd.cclear.layer_count == 1);
   cmd.cclear.layer_count = 0;

   /* 2. OOM rollback on non-tail in-place coalescing with open compute stream:
    * fail on batch 1 (of 2) and verify control_streams, sync.last_any, and
    * current_cs.cs are left intact without leaking partial streams. */
   struct hk_cs *oom_v0 = record_render(&cmd);
   struct hk_cs *oom_v1 = record_render(&cmd);
   struct hk_cs *oom_v2 = record_render(&cmd);
   struct hk_cs *oom_v3 = record_render(&cmd);
   struct hk_cs *oom_d = record_render(&cmd);
   oom_d->stats.cmds = 1;
   struct hk_cs *open_cdm = hk_cs_create(&cmd, true);
   assert(open_cdm);
   list_addtail(&open_cdm->node, &cmd.control_streams);
   hk_sync_stream_created(&cmd, open_cdm, &cmd.current_cs.cs, true);
   cmd.current_cs.cs = open_cdm;

   struct hk_image img_256_b = make_clear_test_image(
      &local_mem, 0x60000000ULL, 0x1000000ULL, 256, 256,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   cmd.state.evicted_carry_clear_count = 4;
   cmd.state.evicted_carry_clears[0] = (struct hk_deferred_clear){
      .image = &imgs[1], .aspects = VK_IMAGE_ASPECT_COLOR_BIT, .vdm_cs = oom_v0,
      .from_gfx = true, .non_att_visible = true,
   };
   cmd.state.evicted_carry_clears[1] = (struct hk_deferred_clear){
      .image = &imgs[2], .aspects = VK_IMAGE_ASPECT_COLOR_BIT, .vdm_cs = oom_v1,
      .from_gfx = true, .non_att_visible = true,
   };
   cmd.state.evicted_carry_clears[2] = (struct hk_deferred_clear){
      .image = &imgs[0], .aspects = VK_IMAGE_ASPECT_COLOR_BIT, .vdm_cs = oom_v2,
      .from_gfx = true, .non_att_visible = true,
   };
   cmd.state.evicted_carry_clears[3] = (struct hk_deferred_clear){
      .image = &img_256_b, .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = oom_v3, .from_gfx = true, .non_att_visible = true,
   };

   const size_t recs_before_oom = cmd.sync_pass_records.size;
   mock_coalesce_render = true;
   mock_coalesce_fail_at = 1;
   mock_coalesce_count = 0;
   hk_coalesce_evicted_deferred_clears(&cmd, "unit test oom");
   mock_coalesce_render = false;
   mock_coalesce_fail_at = -1;

   assert(cmd.current_cs.cs == open_cdm);
   assert(cmd.sync.last_any[HK_SYNC_VDM] == oom_d);
   assert(cmd.sync_pass_records.size == recs_before_oom);
   unsigned total_after_oom = 0;
   list_for_each_entry(struct hk_cs, it, &cmd.control_streams, node)
      total_after_oom++;
   assert(total_after_oom == 5 + 5 + 1);
   cmd.current_cs.cs = NULL;

   /* 3. Capacity guard: when deferred_clear_count + pass_atts exceeds
    * HK_MAX_DEFERRED_CLEARS, non_att_visible clears flush ahead of the pass
    * so the new multi-attachment clear pass is never refused deferral. */
   struct hk_image extra_imgs[HK_MAX_DEFERRED_CLEARS];
   cmd.state.deferred_clear_count = HK_MAX_DEFERRED_CLEARS - 2;
   for (unsigned i = 0; i < cmd.state.deferred_clear_count; ++i) {
      extra_imgs[i] = make_clear_test_image(
         &local_mem, 0x80000000ULL + (uint64_t)i * 0x1000000ULL, 0x100000ULL,
         64, 64, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
         1, 1);
      extra_imgs[i].va_bind_tracked = true;
      cmd.state.deferred_clear[i] = (struct hk_deferred_clear){
         .image = &extra_imgs[i],
         .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
         .vdm_cs = oom_v0,
         .from_gfx = true,
         .non_att_visible = true,
      };
   }
   struct hk_image cap_img = make_clear_test_image(
      &local_mem, 0xA0000000ULL, 0x100000ULL, 64, 64,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, 1, 1);
   struct hk_image_view cap_view = make_clear_test_view(
      &cap_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   VkRenderingAttachmentInfo cap_atts[3];
   for (unsigned i = 0; i < 3; ++i) {
      cap_atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&cap_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   VkRenderingInfo cap_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 3,
      .pColorAttachments = cap_atts,
   };
   bool cap_carried = true;
   hk_flush_deferred_clears_for_render_ex(&cmd, &cap_rp, &cap_carried, true);
   assert(!cap_carried);
   assert(cmd.state.deferred_clear_count == 0);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_deferred_clear_retain_across_compute_and_non_aliased_barriers(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};
   struct hk_image img_a = make_clear_test_image(
      &local_mem, 0x10000000ULL, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   img_a.va_bind_tracked = true;
   img_a.has_va_alias = 0;
   struct hk_image_view view_a = make_clear_test_view(
      &img_a, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   struct hk_image img_b = make_clear_test_image(
      &local_mem, 0x20000000ULL, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   img_b.va_bind_tracked = true;
   img_b.has_va_alias = 0;

   struct hk_image img_c = make_clear_test_image(
      &local_mem, 0x30000000ULL, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      0, 1, 1);
   img_c.va_bind_tracked = true;
   img_c.has_va_alias = 0;

   /* 1. ALIAS_BIT non-aliased image in COLOR_ATTACHMENT_OPTIMAL survives both
    * a global VkMemoryBarrier2 and a same-layout image barrier with non-local
    * dstAccessMask, staying non_att_visible=false and absorbing cleanly with
    * fill=false. */
   struct hk_cs *vdm_a = record_render(&cmd);
   vdm_a->cr.process_empty_tiles = true;
   vdm_a->cr.width = 1920;
   vdm_a->cr.height = 1080;
   vdm_a->tib.nr_samples = 1;
   vdm_a->g17p_pass_ends = true;
   cmd.current_cs.gfx = vdm_a;
   cmd.sync.pass_vdm = vdm_a;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {1920, 1080}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &view_a,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == vdm_a);
   assert(cmd.state.deferred_clear[0].att_layout_only);
   assert(!cmd.state.deferred_clear[0].non_att_visible);

   VkMemoryBarrier2 global_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask =
         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
   };
   VkDependencyInfo global_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &global_mb,
   };
   assert(!hk_deferred_clear_barrier_flushes(&cmd, &global_dep));
   hk_barrier_deferred_clears(&cmd, &global_dep);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].att_layout_only);
   assert(!cmd.state.deferred_clear[0].non_att_visible);

   VkImageMemoryBarrier2 same_layout_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&img_a),
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .levelCount = 1,
         .layerCount = 1,
      },
   };
   VkDependencyInfo same_layout_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &same_layout_ib,
   };
   assert(!hk_deferred_clear_barrier_flushes(&cmd, &same_layout_dep));
   hk_barrier_deferred_clears(&cmd, &same_layout_dep);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].att_layout_only);
   assert(!cmd.state.deferred_clear[0].non_att_visible);

   VkRenderingAttachmentInfo load_a_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&view_a),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo load_a_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {1920, 1080}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &load_a_att,
   };
   VkRenderingInfo copy;
   VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
   last_fill_cs = NULL;
   const VkRenderingInfo *taken =
      hk_take_deferred_clears(&cmd, &load_a_rp, &copy, copy_col, &copy_z,
                              &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(cmd.state.deferred_clear_count == 0);
   assert(last_fill_cs == NULL);
   assert(list_is_empty(&cmd.control_streams));

   /* 2. Kept-VDM retention across explicit-layout compute stream:
    * - survives hk_cmd_buffer_get_cs(cmd, true) under deferred_clear_compute_retain
    * - arms carried_across_draw = true while still invalidating pending stores
    * - Path A: later LOAD_OP_LOAD absorbs it, drops V1 cleanly, preserves V0 -> C,
    *   and retreats dormant_intra_cb after_cs from V1 to V0 with no_merge=true. */
   struct hk_cs *v0 = record_render(&cmd);
   struct hk_cs *v1 = record_render(&cmd);
   v1->cr.process_empty_tiles = true;
   v1->cr.width = 1920;
   v1->cr.height = 1080;
   v1->tib.nr_samples = 1;
   v1->g17p_pass_ends = true;
   cmd.current_cs.gfx = v1;
   cmd.sync.pass_vdm = v1;
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == v1);
   assert(!cmd.state.deferred_clear[0].carried_across_draw);

   struct hk_g17p_storage_intra_cb_entry ic = {
      .entry = {.image = &img_b, .mip_count = 1, .layer_count = 1},
      .after_cs = v1,
   };
   util_dynarray_append(&cmd.g17p_storage.dormant_intra_cb, ic);
   cmd.state.pending_z_store.cs = v0;
   cmd.state.pending_msaa_resolve.cs = v0;
   cmd.state.pending_dual_store.cs = v0;

   cmd.state.deferred_clear_compute_retain = true;
   struct hk_cs *comp = hk_cmd_buffer_get_cs(&cmd, true);
   cmd.state.deferred_clear_compute_retain = false;
   assert(comp != NULL);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == v1);
   assert(cmd.state.deferred_clear[0].carried_across_draw);
   assert(cmd.state.pending_z_store.cs == NULL);
   assert(cmd.state.pending_msaa_resolve.cs == NULL);
   assert(cmd.state.pending_dual_store.cs == NULL);
   comp->stats.cmds = 1;
   hk_cmd_buffer_end_compute(&cmd);

   taken = hk_take_deferred_clears(&cmd, &load_a_rp, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(cmd.state.deferred_clear_count == 0);
   struct hk_cs *streams[8];
   unsigned n = 0;
   list_for_each_entry(struct hk_cs, it, &cmd.control_streams, node)
      streams[n++] = it;
   assert(n == 2 && streams[0] == v0 && streams[1] == comp);
   struct hk_g17p_storage_intra_cb_entry *ic_out =
      cmd.g17p_storage.dormant_intra_cb.data;
   assert(ic_out->after_cs == v0);
   assert(v0->g17p_storage_no_merge);
   util_dynarray_clear(&cmd.g17p_storage.dormant_intra_cb);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_recycle_for_cmd(&cmd, cs);
   }

   /* 3. Path B: retained kept-VDM that is NEVER absorbed stays in place before
    * the compute stream when flushed (zero post-compute CDM fill!). */
   struct hk_cs *v_stay = record_render(&cmd);
   v_stay->cr.process_empty_tiles = true;
   v_stay->cr.width = 1920;
   v_stay->cr.height = 1080;
   v_stay->tib.nr_samples = 1;
   v_stay->g17p_pass_ends = true;
   cmd.current_cs.gfx = v_stay;
   cmd.sync.pass_vdm = v_stay;
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;

   cmd.state.deferred_clear_compute_retain = true;
   struct hk_cs *comp2 = hk_cmd_buffer_get_cs(&cmd, true);
   cmd.state.deferred_clear_compute_retain = false;
   assert(comp2 != NULL);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].carried_across_draw);
   comp2->stats.cmds = 1;
   hk_cmd_buffer_end_compute(&cmd);

   last_fill_cs = NULL;
   hk_flush_deferred_clears(&cmd);
   assert(cmd.state.deferred_clear_count == 0);
   assert(last_fill_cs == NULL);
   n = 0;
   list_for_each_entry(struct hk_cs, it, &cmd.control_streams, node)
      streams[n++] = it;
   assert(n == 2 && streams[0] == v_stay && streams[1] == comp2);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_recycle_for_cmd(&cmd, cs);
   }

   /* 4. Selective compute flush + sibling VDM grouping: V_a (att_layout_only)
    * stays deferred while V_bc (B=att_layout_only + C=GENERAL) flushes BOTH
    * siblings together! */
   struct hk_cs *v_a = record_render(&cmd);
   struct hk_cs *v_bc = record_render(&cmd);
   cmd.state.deferred_clear_count = 3;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &img_a,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v_a,
      .from_gfx = true,
      .att_layout_only = true,
   };
   cmd.state.deferred_clear[1] = (struct hk_deferred_clear){
      .image = &img_b,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v_bc,
      .from_gfx = true,
      .att_layout_only = true,
   };
   cmd.state.deferred_clear[2] = (struct hk_deferred_clear){
      .image = &img_c,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v_bc,
      .from_gfx = true,
      .att_layout_only = false, /* GENERAL -> forces sibling B to flush too */
   };
   last_fill_cs = NULL;
   hk_flush_deferred_clears_for_compute(&cmd);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].image == &img_a);
   assert(cmd.state.deferred_clear[0].vdm_cs == v_a);
   assert(cmd.state.deferred_clear[0].carried_across_draw);
   assert(last_fill_cs != NULL); /* V_bc was unkept into CDM fills */

   /* Selective barrier flush: aliased img_b flushes on global VkMemoryBarrier2
    * while disjoint non-aliased img_a stays deferred! */
   struct hk_cs *v_b_alias = record_render(&cmd);
   img_b.has_va_alias = 1;
   cmd.state.deferred_clear[0].carried_across_draw = false;
   cmd.state.deferred_clear[1] = (struct hk_deferred_clear){
      .image = &img_b,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v_b_alias,
      .from_gfx = true,
      .att_layout_only = true,
   };
   cmd.state.deferred_clear_count = 2;
   last_fill_cs = NULL;
   hk_barrier_deferred_clears(&cmd, &global_dep);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].image == &img_a);
   assert(!cmd.state.deferred_clear[0].non_att_visible);
   assert(cmd.state.deferred_clear[0].carried_across_draw);
   assert(last_fill_cs != NULL);
   img_b.has_va_alias = 0;
   hk_flush_deferred_clears(&cmd);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_recycle_for_cmd(&cmd, cs);
   }

   /* 5. Split D/S aspect isolation and TRANSFER_DST -> DEPTH_ATTACHMENT
    * att_layout_only upgrade. */
   struct hk_image img_ds = make_clear_test_image(
      &local_mem, 0x40000000ULL, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   img_ds.va_bind_tracked = true;
   img_ds.has_va_alias = 0;

   struct hk_cs *v_ds = record_render(&cmd);
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &img_ds,
      .aspects = VK_IMAGE_ASPECT_DEPTH_BIT,
      .vdm_cs = v_ds,
      .from_gfx = true,
      .att_layout_only = true,
   };
   VkImageMemoryBarrier2 stencil_only_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&img_ds),
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT,
         .levelCount = 1,
         .layerCount = 1,
      },
   };
   VkDependencyInfo stencil_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &stencil_only_ib,
   };
   assert(!hk_deferred_clear_barrier_flushes(&cmd, &stencil_dep));
   hk_barrier_deferred_clears(&cmd, &stencil_dep);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].att_layout_only);
   assert(!cmd.state.deferred_clear[0].non_att_visible);

   /* Upgrade att_layout_only on clean TRANSFER_DST -> DEPTH_ATTACHMENT. */
   cmd.state.deferred_clear[0].att_layout_only = false;
   VkImageMemoryBarrier2 xfer_to_depth = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
      .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&img_ds),
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
         .levelCount = 1,
         .layerCount = 1,
      },
   };
   VkDependencyInfo xfer_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &xfer_to_depth,
   };
   hk_barrier_deferred_clears(&cmd, &xfer_dep);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].att_layout_only);
   assert(!cmd.state.deferred_clear[0].non_att_visible);
   hk_flush_deferred_clears(&cmd);

   /* 6. Exhaustive negative / fail-closed controls: every unsafe state MUST
    * reject retention and flush! */
   for (unsigned neg = 0; neg < 12; ++neg) {
      struct hk_image neg_img = make_clear_test_image(
         &local_mem, 0x50000000ULL, 0x1000000ULL, 1920, 1080,
         VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         VK_IMAGE_CREATE_ALIAS_BIT, neg == 3 ? 2 : 1, neg == 4 ? 2 : 1);
      neg_img.va_bind_tracked = (neg != 2);
      neg_img.has_va_alias = (neg == 1) ? 1 : 0;
      local_mem.alias_fd = (neg == 7);
      local_mem.vk.export_handle_types =
         (neg == 8) ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT : 0;

      struct hk_cs *v_neg = record_render(&cmd);
      if (neg == 9)
         v_neg->timestamp.start.handle = 1;
      cmd.state.deferred_clear_count = 1;
      cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
         .image = &neg_img,
         .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
         .vdm_cs = (neg == 5) ? NULL : v_neg,
         .from_gfx = true,
         .att_layout_only = (neg != 0),
         .non_att_visible = (neg == 10),
      };
      if (neg == 11) {
         neg_img.g17p_storage_decomp = true;
         cmd.state.deferred_clear[0].layout_hidden = false;
      }

      if (neg == 6) {
         /* Even a retainable entry MUST flush when retain flag is false
          * (transfers / meta). */
         assert(hk_deferred_clear_can_retain_across_compute(
            &cmd, &cmd.state.deferred_clear[0]));
         cmd.state.deferred_clear_compute_retain = false;
         struct hk_cs *cs_meta = hk_cmd_buffer_get_cs(&cmd, true);
         assert(cs_meta != NULL);
         assert(cmd.state.deferred_clear_count == 0);
         hk_cmd_buffer_end_compute(&cmd);
      } else {
         assert(!hk_deferred_clear_can_retain_across_compute(
            &cmd, &cmd.state.deferred_clear[0]));
         hk_flush_deferred_clears_for_compute(&cmd);
         assert(cmd.state.deferred_clear_count == 0);
      }
      local_mem.alias_fd = false;
      local_mem.vk.export_handle_types = 0;
      list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
         list_del(&cs->node);
         hk_cs_recycle_for_cmd(&cmd, cs);
      }
   }

   /* Negative barrier controls: HOST_READ, QFOT, UNDEFINED, overlapping buffer,
    * overlapping alias image, and COLOR_ATT -> SHADER_READ_ONLY transition. */
   struct hk_cs *v_bar = record_render(&cmd);
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &img_a,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v_bar,
      .from_gfx = true,
      .att_layout_only = true,
   };
   VkMemoryBarrier2 host_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   VkDependencyInfo host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &host_mb,
   };
   assert(hk_deferred_clear_barrier_flushes(&cmd, &host_dep));

   VkImageMemoryBarrier2 qfot_ib = same_layout_ib;
   qfot_ib.srcQueueFamilyIndex = 0;
   qfot_ib.dstQueueFamilyIndex = 1;
   VkDependencyInfo qfot_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &qfot_ib,
   };
   assert(hk_deferred_clear_barrier_flushes(&cmd, &qfot_dep));

   VkImageMemoryBarrier2 undef_ib = same_layout_ib;
   undef_ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   VkDependencyInfo undef_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_ib,
   };
   assert(hk_deferred_clear_barrier_flushes(&cmd, &undef_dep));

   struct hk_buffer overlap_buf = {0};
   overlap_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   overlap_buf.vk.device_address = img_a.planes[0].addr + 0x1000;
   overlap_buf.vk.size = 0x1000;
   VkBufferMemoryBarrier2 overlap_bb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = hk_buffer_to_handle(&overlap_buf),
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   VkDependencyInfo overlap_bdep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &overlap_bb,
   };
   assert(hk_deferred_clear_barrier_flushes(&cmd, &overlap_bdep));

   struct hk_image alias_overlap = make_clear_test_image(
      &local_mem, img_a.planes[0].addr, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   VkImageMemoryBarrier2 alias_ib = same_layout_ib;
   alias_ib.image = hk_image_to_handle(&alias_overlap);
   VkDependencyInfo alias_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &alias_ib,
   };
   assert(hk_deferred_clear_barrier_flushes(&cmd, &alias_dep));

   /* COLOR_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL clears
    * att_layout_only, marks non_att_visible, and forces compute flush. */
   VkImageMemoryBarrier2 to_ro_ib = same_layout_ib;
   to_ro_ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   VkDependencyInfo to_ro_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_ro_ib,
   };
   hk_barrier_deferred_clears(&cmd, &to_ro_dep);
   assert(cmd.state.deferred_clear_count == 1);
   assert(!cmd.state.deferred_clear[0].att_layout_only);
   assert(cmd.state.deferred_clear[0].non_att_visible);
   hk_flush_deferred_clears_for_compute(&cmd);
   assert(cmd.state.deferred_clear_count == 0);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_deferred_clear_retain_non_att_visible_across_disjoint_compute(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};
   const VkImageUsageFlags rt_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_STORAGE_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   struct hk_image img_a = make_clear_test_image(
      &local_mem, 0x10000000ULL, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, rt_usage, 0, 1,
      1);
   img_a.va_bind_tracked = true;
   img_a.has_va_alias = 0;
   img_a.g17p_storage_decomp = true;
   struct hk_image_view view_a = make_clear_test_view(
      &img_a, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   struct hk_image img_b = make_clear_test_image(
      &local_mem, 0x20000000ULL, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, rt_usage, 0, 1,
      1);
   img_b.va_bind_tracked = true;
   img_b.has_va_alias = 0;
   img_b.g17p_storage_decomp = true;
   struct hk_image_view view_b = make_clear_test_view(
      &img_b, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   struct hk_image img_ao = make_clear_test_image(
      &local_mem, 0x30000000ULL, 0x400000ULL, 1920, 1080, VK_FORMAT_R16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, 0, 1, 1);
   img_ao.va_bind_tracked = true;
   img_ao.has_va_alias = 0;

   const uint64_t bloom_a = hk_image_att_bloom(&img_a.vk);
   const uint64_t bloom_b = hk_image_att_bloom(&img_b.vk);
   const uint64_t bloom_ao = hk_image_att_bloom(&img_ao.vk);
   assert(bloom_a && bloom_a != UINT64_MAX);
   assert(bloom_b && bloom_b != UINT64_MAX);
   assert(bloom_ao && bloom_ao != UINT64_MAX);
   assert((bloom_a & bloom_b) == 0);
   assert((bloom_a & bloom_ao) == 0);
   assert((bloom_b & bloom_ao) == 0);

   struct hk_descriptor_set_layout layout_ok = {0};
   struct hk_descriptor_set set_ao = {
      .layout = &layout_ok,
      .cs_img_bloom = bloom_ao,
      .cs_storage_img_bloom = bloom_ao,
   };
   struct hk_descriptor_set set_hit_a = {
      .layout = &layout_ok,
      .cs_img_bloom = bloom_a | bloom_ao,
      .cs_storage_img_bloom = bloom_ao,
   };
   static struct hk_push_descriptor_set push_ao;
   static struct hk_push_descriptor_set push_hit_a;
   memset(&push_ao, 0, sizeof(push_ao));
   memset(&push_hit_a, 0, sizeof(push_hit_a));
   push_ao.cs_img_bloom = bloom_ao;
   push_ao.cs_storage_img_bloom = bloom_ao;
   push_hit_a.cs_img_bloom = bloom_a;

   struct hk_shader cs_img = {
      .info = {
         .stage = MESA_SHADER_COMPUTE,
         .reads_images = true,
         .writes_images = true,
      },
   };
   struct hk_shader cs_ssbo = {
      .info = {
         .stage = MESA_SHADER_COMPUTE,
      },
   };

   VkImageMemoryBarrier2 end_rp_ibs[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_a),
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
         },
      },
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_b),
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
         },
      },
   };
   VkDependencyInfo end_rp_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 2,
      .pImageMemoryBarriers = end_rp_ibs,
   };

   /* 1. Positive end-to-end: empty 2-RT clear pass transitioned to
    * SHADER_READ_ONLY_OPTIMAL (att_layout_only=false, non_att_visible=true,
    * layout_hidden=true) stays deferred across both a disjoint image compute
    * dispatch and a pure-SSBO dispatch (zero LIBAGX_FILL_UINT4 fills), then
    * absorbs cleanly as DC_LAZY in the following 2-RT render pass. */
   struct hk_cs *v0 = record_render(&cmd);
   struct hk_cs *v_clear = record_render(&cmd);
   v_clear->cr.process_empty_tiles = true;
   v_clear->cr.width = 1920;
   v_clear->cr.height = 1080;
   v_clear->tib.nr_samples = 1;
   v_clear->g17p_pass_ends = true;
   cmd.current_cs.gfx = v_clear;
   cmd.sync.pass_vdm = v_clear;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {1920, 1080}},
      .layer_count = 1,
      .color_att_count = 2,
      .color_att[0] = {
         .iview = &view_a,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
      .color_att[1] = {
         .iview = &view_b,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 2);

   hk_barrier_deferred_clears(&cmd, &end_rp_dep);
   assert(cmd.state.deferred_clear_count == 2);
   for (unsigned i = 0; i < 2; ++i) {
      assert(!cmd.state.deferred_clear[i].att_layout_only);
      assert(cmd.state.deferred_clear[i].non_att_visible);
      assert(cmd.state.deferred_clear[i].layout_hidden);
      assert(!hk_deferred_clear_can_retain_across_compute(
         &cmd, &cmd.state.deferred_clear[i]));
   }

   cmd.state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
   cmd.state.cs.descriptors.sets[0] = &set_ao;
   const uint64_t b_ao =
      hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img);
   assert(b_ao == bloom_ao);

   fill_count = 0;
   last_fill_cs = NULL;
   cmd.state.deferred_clear_compute_bloom = b_ao;
   cmd.state.deferred_clear_compute_bloom_valid = true;
   cmd.state.deferred_clear_compute_retain = true;
   struct hk_cs *comp = hk_cmd_buffer_get_cs(&cmd, true);
   cmd.state.deferred_clear_compute_retain = false;
   cmd.state.deferred_clear_compute_bloom_valid = false;
   assert(comp != NULL);
   assert(fill_count == 0 && last_fill_cs == NULL);
   assert(cmd.state.deferred_clear_count == 2);
   assert(cmd.state.deferred_clear[0].vdm_cs == v_clear &&
          cmd.state.deferred_clear[0].carried_across_draw);
   assert(cmd.state.deferred_clear[1].vdm_cs == v_clear &&
          cmd.state.deferred_clear[1].carried_across_draw);

   /* Pure-SSBO dispatch (no image accesses -> bloom 0) also retains cleanly. */
   cmd.state.cs.descriptors.bound_sets_mask = 0;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_ssbo) == 0);
   cmd.state.deferred_clear_compute_bloom = 0;
   cmd.state.deferred_clear_compute_bloom_valid = true;
   cmd.state.deferred_clear_compute_retain = true;
   assert(hk_cmd_buffer_get_cs(&cmd, true) == comp);
   cmd.state.deferred_clear_compute_retain = false;
   cmd.state.deferred_clear_compute_bloom_valid = false;
   assert(cmd.state.deferred_clear_count == 2);
   assert(fill_count == 0);

   comp->stats.cmds = 1;
   hk_cmd_buffer_end_compute(&cmd);

   VkRenderingAttachmentInfo load_ab_atts[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_a),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_b),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   VkRenderingInfo load_ab_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {1920, 1080}},
      .layerCount = 1,
      .colorAttachmentCount = 2,
      .pColorAttachments = load_ab_atts,
   };
   VkRenderingInfo copy;
   VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
   struct hk_lazy_clear_vdm_list lazy = {0};
   struct hk_deferred_clear lazy_fills[HK_MAX_DEFERRED_CLEARS];
   unsigned lazy_fill_count = 0;
   const VkRenderingInfo *taken = hk_take_deferred_clears_full(
      &cmd, &load_ab_rp, &copy, copy_col, &copy_z, &copy_s, &lazy, lazy_fills,
      &lazy_fill_count);
   assert(taken == &copy);
   assert(copy.pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(copy.pColorAttachments[1].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(cmd.state.deferred_clear_count == 0);
   assert(lazy.count == 1 && lazy.vdms[0] == v_clear);
   assert(lazy.any_store);
   assert(lazy.bloom == (bloom_a | bloom_b));
   assert(lazy_fill_count == 0);
   assert(fill_count == 0);

   hk_drop_deferred_clear_vdm(&cmd, v_clear);
   struct hk_cs *streams[8];
   unsigned n = 0;
   list_for_each_entry(struct hk_cs, it, &cmd.control_streams, node)
      streams[n++] = it;
   assert(n == 2 && streams[0] == v0 && streams[1] == comp);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_recycle_for_cmd(&cmd, cs);
   }
   cmd.state.evicted_carry_clear_count = 0;
   hk_sync_reset(&cmd);

   /* 2. Mid-compute bloom hit (Dispatch #1 disjoint, Dispatch #2 samples
    * img_a): evicts BOTH img_a and sibling img_b sharing v_clear2 while
    * KEEPING v_clear2 ahead of comp2 (zero post-Dispatch-#1 CDM fill!). */
   struct hk_cs *v_clear2 = record_render(&cmd);
   v_clear2->cr.process_empty_tiles = true;
   v_clear2->cr.width = 1920;
   v_clear2->cr.height = 1080;
   v_clear2->tib.nr_samples = 1;
   v_clear2->g17p_pass_ends = true;
   cmd.current_cs.gfx = v_clear2;
   cmd.sync.pass_vdm = v_clear2;
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   hk_barrier_deferred_clears(&cmd, &end_rp_dep);
   assert(cmd.state.deferred_clear_count == 2);

   cmd.state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
   cmd.state.cs.descriptors.sets[0] = &set_ao;
   fill_count = 0;
   last_fill_cs = NULL;
   cmd.state.deferred_clear_compute_bloom =
      hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img);
   cmd.state.deferred_clear_compute_bloom_valid = true;
   cmd.state.deferred_clear_compute_retain = true;
   struct hk_cs *comp2 = hk_cmd_buffer_get_cs(&cmd, true);
   assert(comp2 != NULL && cmd.state.deferred_clear_count == 2);
   assert(cmd.state.deferred_clear[0].carried_across_draw);

   /* Dispatch #2 binds img_a -> evicts both siblings, keeps v_clear2 intact. */
   cmd.state.cs.descriptors.sets[0] = &set_hit_a;
   const uint64_t b_hit_a =
      hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img);
   assert(b_hit_a == (bloom_a | bloom_ao));
   cmd.state.deferred_clear_compute_bloom = b_hit_a;
   assert(hk_cmd_buffer_get_cs(&cmd, true) == comp2);
   cmd.state.deferred_clear_compute_retain = false;
   cmd.state.deferred_clear_compute_bloom_valid = false;
   assert(cmd.state.deferred_clear_count == 0);
   assert(fill_count == 0 && last_fill_cs == NULL);
   comp2->stats.cmds = 1;
   hk_cmd_buffer_end_compute(&cmd);

   n = 0;
   list_for_each_entry(struct hk_cs, it, &cmd.control_streams, node)
      streams[n++] = it;
   assert(n == 2 && streams[0] == v_clear2 && streams[1] == comp2);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_recycle_for_cmd(&cmd, cs);
   }
   cmd.state.evicted_carry_clear_count = 0;
   hk_sync_reset(&cmd);

   /* 3. Dispatch #1 itself sampling img_a (carried_across_draw == false)
    * flushes immediately, matching baseline behavior. */
   struct hk_cs *v_clear3 = record_render(&cmd);
   v_clear3->cr.process_empty_tiles = true;
   v_clear3->cr.width = 1920;
   v_clear3->cr.height = 1080;
   v_clear3->tib.nr_samples = 1;
   v_clear3->g17p_pass_ends = true;
   cmd.current_cs.gfx = v_clear3;
   cmd.sync.pass_vdm = v_clear3;
   cmd.state.gfx.render.color_att_count = 1;
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   hk_barrier_deferred_clears(&cmd, &end_rp_dep);
   assert(cmd.state.deferred_clear_count == 1);

   cmd.state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
   cmd.state.cs.descriptors.sets[0] = &set_hit_a;
   last_fill_cs = NULL;
   cmd.state.deferred_clear_compute_bloom =
      hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img);
   cmd.state.deferred_clear_compute_bloom_valid = true;
   cmd.state.deferred_clear_compute_retain = true;
   struct hk_cs *comp3 = hk_cmd_buffer_get_cs(&cmd, true);
   cmd.state.deferred_clear_compute_retain = false;
   cmd.state.deferred_clear_compute_bloom_valid = false;
   assert(comp3 != NULL);
   assert(cmd.state.deferred_clear_count == 0);
   assert(last_fill_cs != NULL);
   hk_cmd_buffer_end_compute(&cmd);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_recycle_for_cmd(&cmd, cs);
   }
   cmd.state.evicted_carry_clear_count = 0;
   hk_sync_reset(&cmd);

   /* 4. Exhaustive negative / fail-closed controls on compute dispatch bloom. */
   cmd.state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
   cmd.state.cs.descriptors.sets[0] = &set_ao;
   cmd.state.cs.descriptors.push_active = 0;
   cmd.state.cs.descriptors.buffer_active = 0;
   cmd.state.cs.descriptors.root.cs.trace_rays_addr = 0;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == bloom_ao);

   cmd.in_meta = true;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);
   cmd.in_meta = false;

   cmd.sync.xfer_depth = 1;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);
   cmd.sync.xfer_depth = 0;

   cs_img.info.stage = MESA_SHADER_FRAGMENT;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);
   cs_img.info.stage = MESA_SHADER_COMPUTE;

   cmd.state.cs.descriptors.root.cs.trace_rays_addr = 0x1000;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);
   cmd.state.cs.descriptors.root.cs.trace_rays_addr = 0;

   cs_img.b.info.uses_ray_traversal = true;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);
   cs_img.b.info.uses_ray_traversal = false;

   cs_img.info.reads_texel_buffers = true;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);
   cs_img.info.reads_texel_buffers = false;

   cs_img.info.writes_texel_buffers = true;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);
   cs_img.info.writes_texel_buffers = false;

   cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);
   cmd.state.cs.descriptors.buffer_active = 0;

   layout_ok.has_uab_cs_images = true;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);
   layout_ok.has_uab_cs_images = false;

   set_ao.cs_img_unsafe = true;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);
   set_ao.cs_img_unsafe = false;

   cmd.state.cs.descriptors.push_active = BITFIELD_BIT(1);
   cmd.state.cs.descriptors.push[1] = &push_ao;
   push_ao.cs_img_unsafe = true;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);
   push_ao.cs_img_unsafe = false;

   cmd.state.cs.descriptors.push[1] = &push_hit_a;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) ==
          (bloom_a | bloom_ao));
   cmd.state.cs.descriptors.push_active = 0;

   cmd.state.cs.descriptors.bound_sets_mask = 0;
   assert(hk_deferred_clear_compute_dispatch_bloom(&cmd, &cs_img) == UINT64_MAX);

   /* 5. Exhaustive negative / fail-closed controls on Tier-2 retention. */
   struct hk_cs *v_neg = record_render(&cmd);
   struct hk_deferred_clear base_e = {
      .image = &img_a,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v_neg,
      .from_gfx = true,
      .layout_hidden = true,
      .att_layout_only = false,
      .non_att_visible = true,
   };
   assert(hk_deferred_clear_can_retain_across_compute_bloom(&cmd, &base_e,
                                                            bloom_ao));
   assert(!hk_deferred_clear_can_retain_across_compute_bloom(&cmd, &base_e,
                                                             UINT64_MAX));
   assert(!hk_deferred_clear_can_retain_across_compute_bloom(&cmd, &base_e,
                                                             bloom_a));

   struct hk_deferred_clear e = base_e;
   e.layout_hidden = false;
   assert(!hk_deferred_clear_can_retain_across_compute_bloom(&cmd, &e,
                                                             bloom_ao));

   e = base_e;
   e.from_gfx = false;
   assert(!hk_deferred_clear_can_retain_across_compute_bloom(&cmd, &e,
                                                             bloom_ao));

   e = base_e;
   e.vdm_cs = NULL;
   assert(!hk_deferred_clear_can_retain_across_compute_bloom(&cmd, &e,
                                                             bloom_ao));

   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   assert(!hk_deferred_clear_can_retain_across_compute_bloom(&cmd, &base_e,
                                                             bloom_ao));
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;

   img_a.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
   assert(!hk_deferred_clear_can_retain_across_compute_bloom(&cmd, &base_e,
                                                             bloom_ao));
   img_a.vk.create_flags = 0;

   img_a.has_va_alias = 1;
   assert(!hk_deferred_clear_can_retain_across_compute_bloom(&cmd, &base_e,
                                                             bloom_ao));
   img_a.has_va_alias = 0;

   img_a.has_buf_va_alias = 1;
   assert(!hk_deferred_clear_can_retain_across_compute_bloom(&cmd, &base_e,
                                                             bloom_ao));
   img_a.has_buf_va_alias = 0;

   img_a.va_bind_tracked = false;
   assert(!hk_deferred_clear_can_retain_across_compute_bloom(&cmd, &base_e,
                                                             bloom_ao));
   img_a.va_bind_tracked = true;

   /* Unset deferred_clear_compute_bloom_valid defaults to UINT64_MAX. */
   cmd.state.deferred_clear_compute_bloom = bloom_ao;
   cmd.state.deferred_clear_compute_bloom_valid = false;
   assert(hk_deferred_clear_active_compute_bloom(&cmd) == UINT64_MAX);
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear[0] = base_e;
   hk_flush_deferred_clears_for_compute(&cmd);
   assert(cmd.state.deferred_clear_count == 0);
   hk_cmd_buffer_end_compute(&cmd);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
init_rpack_fold_cmd(struct hk_device *dev, struct hk_cmd_pool *pool,
                    struct hk_cmd_buffer *cmd)
{
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[256 * 1024];
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.pool = &pool->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   list_inithead(&cmd->control_streams);
   list_inithead(&cmd->vdm_allocations);
   list_inithead(&cmd->uploader.main.bos);
   list_inithead(&cmd->uploader.usc.bos);
   list_inithead(&cmd->uploader.root.bos);
   cmd->uploader.main.map = main_buf;
   cmd->uploader.main.capacity = sizeof(main_buf);
   cmd->uploader.streams.map = stream_buf;
   cmd->uploader.streams.capacity = sizeof(stream_buf);
   hk_sync_reset(cmd);
   hk_render_pack_reset(&cmd->render_pack);
   cmd->render_pack.head_open = true;
   cmd->render_pack.head_epoch = cmd->sync.epoch;
}

static void
fini_rpack_fold_cmd(struct hk_cmd_pool *pool, struct hk_cmd_buffer *cmd)
{
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool->free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_pass_records);
   util_dynarray_fini(&cmd->oq_ends);
   hk_cmd_buffer_reset_lazy_twin_sites(cmd);
   free(cmd->lazy_twin_sites.chunks);
   cmd->lazy_twin_sites = (struct hk_lazy_twin_site_store){0};
   util_dynarray_fini(&cmd->alias_sites);
   util_dynarray_fini(&cmd->render_pack_undef_alias_va);
   util_dynarray_fini(&cmd->render_pack_undef_alias_images);
}

static struct hk_cs *
record_rpack_fold_tail_vdm(struct hk_cmd_buffer *cmd,
                           struct hk_image_view *att_view,
                           struct hk_image *att_img)
{
   struct hk_cs *vdm = record_render(cmd);
   vdm->stats.cmds = 1;
   vdm->stats.calls = 1;
   vdm->g17p_pass_begins = true;
   vdm->g17p_pass_ends = true;
   vdm->sync.att_exact = true;
   if (cmd->sync.last_non_exact_gfx_vdm == vdm)
      cmd->sync.last_non_exact_gfx_vdm = NULL;
   vdm->sync.att_bloom = hk_image_att_bloom(&att_img->vk);
   cmd->current_cs.gfx = NULL;

   struct hk_render_pack_edges *e = &cmd->render_pack;
   e->head_open = false;
   e->tail_open = true;
   e->tail_why = NULL;
   e->tail_dep = HK_M5_MERGE_DEP_LOCAL;
   e->tail_stream = vdm;
   e->tail_seq = vdm->sync.seq;
   e->tail_current = vdm->current;
   e->tail_end = vdm->end;
   e->tail_next_seq = cmd->sync.next_seq;
   e->tail_epoch = cmd->sync.epoch;
   e->tail_pass.area = (VkRect2D){.extent = {256, 256}};
   e->tail_pass.layer_count = 1;
   e->tail_pass.color_count = 1;
   e->tail_pass.att[0] = (struct hk_render_pack_att){
      .iview = att_view,
      .image = &att_img->vk,
      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .samples = 1,
   };
   return vdm;
}

static void
test_render_pack_end_cmd_deferred_barrier_folds(void)
{
   struct hk_physical_device pdev = {0};
   pdev.dev.chip = AGX_CHIP_G17S;
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                             DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   dev.vk.physical = &pdev.vk;

   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);

   struct hk_device_memory mem = {0};
   struct hk_image att_img = make_clear_test_image(
      &mem, 0x20000000ULL, 0x100000ULL, 256, 256, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   struct hk_image other_img = make_clear_test_image(
      &mem, 0x30000000ULL, 0x100000ULL, 256, 256, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, 0, 1, 1);
   while (hk_image_att_bloom(&other_img.vk) ==
          hk_image_att_bloom(&att_img.vk)) {
      other_img.planes[0].addr += 0x100000ULL;
   }
   struct hk_image_view att_view = make_clear_test_view(
      &att_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   /* 1. Multi-stream CB: CDM -> deferred cdm_ro_img_barrier on unrelated image
    *    -> tail VDM -> hk_EndCommandBuffer() folds cdm_ro_img_barriers without
    *    rejecting render_pack.tail as "dependency". */
   {
      struct hk_cmd_buffer cmd;
      init_rpack_fold_cmd(&dev, &pool, &cmd);

      struct hk_cs *cdm = hk_cs_create(&cmd, true);
      assert(cdm);
      cdm->stats.cmds = 1;
      cdm->stats.calls = 1;
      list_addtail(&cdm->node, &cmd.control_streams);
      hk_sync_stream_created(&cmd, cdm, &cmd.current_cs.cs, true);
      cmd.current_cs.cs = NULL;

      VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&other_img),
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&cmd), &dep);
      assert(cmd.sync.cdm_ro_img_barrier_count == 1);

      record_rpack_fold_tail_vdm(&cmd, &att_view, &att_img);
      assert(cmd.sync.cdm_ro_img_barrier_count == 1);
      assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&cmd)) == VK_SUCCESS);
      assert(cmd.sync.cdm_ro_img_barrier_count == 0);
      assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_CDM].cut ==
             cdm);
      assert(cmd.render_pack.tail);
      assert(cmd.render_pack.tail_epoch == cmd.sync.epoch);
      fini_rpack_fold_cmd(&pool, &cmd);
   }

   /* 2. Tail VDM followed by deferred attachment-only barrier (att_barrier_vdm)
    *    keeps render_pack.tail == true across hk_EndCommandBuffer(). */
   {
      struct hk_cmd_buffer cmd;
      init_rpack_fold_cmd(&dev, &pool, &cmd);

      struct hk_cs *vdm = record_rpack_fold_tail_vdm(&cmd, &att_view, &att_img);
      VkMemoryBarrier2 mbar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mbar,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&cmd), &dep);
      assert(cmd.sync.att_barrier_vdm == vdm);
      assert(cmd.render_pack.tail_open);

      assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&cmd)) == VK_SUCCESS);
      assert(cmd.sync.att_barrier_vdm == NULL);
      assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut ==
             vdm);
      assert(cmd.render_pack.tail);
      assert(cmd.render_pack.tail_epoch == cmd.sync.epoch);
      fini_rpack_fold_cmd(&pool, &cmd);
   }

   /* 3. Tail VDM with deferred barrier_skip folds cleanly without rejecting
    *    render_pack.tail. */
   {
      struct hk_cmd_buffer cmd;
      init_rpack_fold_cmd(&dev, &pool, &cmd);

      struct hk_cs *vdm = record_rpack_fold_tail_vdm(&cmd, &att_view, &att_img);
      cmd.sync.barrier_skip[HK_SYNC_VDM] = vdm;
      assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&cmd)) == VK_SUCCESS);
      assert(cmd.sync.barrier_skip[HK_SYNC_VDM] == NULL);
      assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut ==
             vdm);
      assert(cmd.render_pack.tail);
      assert(cmd.render_pack.tail_epoch == cmd.sync.epoch);
      fini_rpack_fold_cmd(&pool, &cmd);
   }

   /* 4. Empty bridge CB with clean head_epoch and pending deferred
    *    cdm_ro_img_barriers preserves head_open and hk_render_pack_is_empty_bridge(). */
   {
      struct hk_cmd_buffer cmd;
      init_rpack_fold_cmd(&dev, &pool, &cmd);

      cmd.sync.cdm_ro_img_barrier_count = 1;
      cmd.sync.cdm_ro_img_barrier_frag_count = 1;
      cmd.sync.cdm_ro_img_barrier_frag_prior = HK_SYNC_COMPUTE;
      cmd.sync.cdm_ro_img_barriers[0] = (struct hk_sync_cdm_ro_img_barrier){
         .img_bloom = hk_image_att_bloom(&other_img.vk),
         .cdm_prior = HK_SYNC_COMPUTE,
         .pending_stages = HK_SYNC_CDM_RO_STAGE_FRAG,
      };
      assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&cmd)) == VK_SUCCESS);
      assert(cmd.sync.cdm_ro_img_barrier_count == 0);
      assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_CDM].prior ==
             HK_SYNC_COMPUTE);
      assert(cmd.render_pack.head_open);
      assert(cmd.render_pack.head_epoch == cmd.sync.epoch);
      assert(hk_render_pack_is_empty_bridge(&cmd));
      fini_rpack_fold_cmd(&pool, &cmd);
   }

   /* 5. Contrasting negative: uses_events == true (vkCmdWaitEvents2) MUST NOT
    *    refresh head_epoch or tail_epoch across end-of-CB folds. */
   {
      struct hk_cmd_buffer cmd;
      init_rpack_fold_cmd(&dev, &pool, &cmd);
      struct hk_cs *vdm = record_rpack_fold_tail_vdm(&cmd, &att_view, &att_img);
      cmd.sync.att_barrier_vdm = vdm;
      cmd.state.uses_events = true;
      assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&cmd)) == VK_SUCCESS);
      assert(!cmd.render_pack.tail);
      assert(cmd.render_pack.tail_why &&
             !strcmp(cmd.render_pack.tail_why, "dependency"));
      fini_rpack_fold_cmd(&pool, &cmd);

      init_rpack_fold_cmd(&dev, &pool, &cmd);
      cmd.sync.cdm_ro_img_barrier_count = 1;
      cmd.sync.cdm_ro_img_barrier_frag_count = 1;
      cmd.sync.cdm_ro_img_barrier_frag_prior = HK_SYNC_COMPUTE;
      cmd.state.uses_events = true;
      assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&cmd)) == VK_SUCCESS);
      assert(!cmd.render_pack.head_open);
      assert(!hk_render_pack_is_empty_bridge(&cmd));
      fini_rpack_fold_cmd(&pool, &cmd);
   }

   /* 6. Contrasting negative: pre-existing unclassified sync.epoch bump before
    *    hk_EndCommandBuffer() MUST remain rejected as "dependency". */
   {
      struct hk_cmd_buffer cmd;
      init_rpack_fold_cmd(&dev, &pool, &cmd);
      struct hk_cs *vdm = record_rpack_fold_tail_vdm(&cmd, &att_view, &att_img);
      cmd.sync.att_barrier_vdm = vdm;
      cmd.sync.epoch++;
      assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&cmd)) == VK_SUCCESS);
      assert(!cmd.render_pack.tail);
      assert(cmd.render_pack.tail_why &&
             !strcmp(cmd.render_pack.tail_why, "dependency"));
      fini_rpack_fold_cmd(&pool, &cmd);

      init_rpack_fold_cmd(&dev, &pool, &cmd);
      cmd.sync.cdm_ro_img_barrier_count = 1;
      cmd.sync.cdm_ro_img_barrier_frag_count = 1;
      cmd.sync.cdm_ro_img_barrier_frag_prior = HK_SYNC_COMPUTE;
      cmd.sync.epoch++;
      assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&cmd)) == VK_SUCCESS);
      assert(!cmd.render_pack.head_open);
      assert(!hk_render_pack_is_empty_bridge(&cmd));
      fini_rpack_fold_cmd(&pool, &cmd);
   }

   /* 7. Contrasting negative: incompatible trailing barrier (queue family
    *    ownership transfer -> HK_M5_MERGE_DEP_END) closes tail_open and MUST
    *    stay rejected even if a deferred barrier folds at hk_EndCommandBuffer(). */
   {
      struct hk_cmd_buffer cmd;
      init_rpack_fold_cmd(&dev, &pool, &cmd);
      struct hk_cs *vdm = record_rpack_fold_tail_vdm(&cmd, &att_view, &att_img);
      VkImageMemoryBarrier2 self_bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = 0,
         .dstQueueFamilyIndex = 1,
         .image = hk_image_to_handle(&att_img),
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &self_bar,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&cmd), &dep);
      assert(!cmd.render_pack.tail_open);
      cmd.sync.att_barrier_vdm = vdm;
      assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&cmd)) == VK_SUCCESS);
      assert(!cmd.render_pack.tail);
      fini_rpack_fold_cmd(&pool, &cmd);
   }
}

/* Regression test for deferred-clear VDM unkeeping leaving dangling
 * gfx_dep[VDM].cut pointers on stack-copied entries. When a recycled hk_cs
 * address was later reused by a VDM that depended on the flushed CDM fill,
 * forgetting that VDM caused dep_forget_stream() to write a self-cut
 * (fill->sync.dep[CDM].cut == fill), which resolved to cdm_barrier == index
 * (> nr_cdm) and EINVAL in the kernel. */
static void
test_unkeep_deferred_clear_vdms_rewrites_gfx_dep(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};
   struct hk_image img_a = make_clear_test_image(
      &local_mem, 0x10000000ULL, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   struct hk_image img_b = make_clear_test_image(
      &local_mem, 0x20000000ULL, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   struct hk_image img_c = make_clear_test_image(
      &local_mem, 0x30000000ULL, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   img_a.va_bind_tracked = true;
   img_b.va_bind_tracked = true;
   img_c.va_bind_tracked = true;
   struct hk_image_view view_a = make_clear_test_view(
      &img_a, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_image_view view_b = make_clear_test_view(
      &img_b, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   /* 1. Full flush (hk_flush_deferred_clears): v0 waits on c0, v1 waits on v0.
    * Unkeeping v1 and v0 must rewrite v1's gfx_dep before recycling v0 so the
    * flushed CDM fill never retains a dangling cut to recycled v0 and preserves
    * the transitive c0 dependency. */
   struct hk_cs *c0 = hk_cmd_buffer_get_cs(&cmd, true);
   assert(c0 != NULL);
   c0->stats.cmds = 1;
   hk_cmd_buffer_end_compute(&cmd);

   struct hk_cs *v0 = record_render(&cmd);
   v0->sync.dep[HK_SYNC_CDM].cut = c0;
   struct hk_cs *v1 = record_render(&cmd);
   v1->sync.dep[HK_SYNC_VDM].cut = v0;

   cmd.state.deferred_clear_count = 2;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &img_a,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v0,
      .from_gfx = true,
      .gfx_dep = {{0}, {.cut = c0}},
   };
   cmd.state.deferred_clear[1] = (struct hk_deferred_clear){
      .image = &img_b,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v1,
      .from_gfx = true,
      .gfx_dep = {{.cut = v0}, {0}},
   };

   last_fill_cs = NULL;
   hk_flush_deferred_clears(&cmd);
   assert(cmd.state.deferred_clear_count == 0);
   assert(last_fill_cs != NULL);
   struct hk_cs *fill = last_fill_cs;
   assert(fill->sync.dep[HK_SYNC_VDM].cut == NULL);
   assert(fill->sync.dep[HK_SYNC_CDM].cut == c0);

   /* Reuse recycled hk_cs slots from pool.free_cs for subsequent VDMs that
    * wait on `fill`, then drop them. Before the fix, `fill->sync.dep[VDM].cut`
    * pointed at recycled `v0` (now `v_later`), so dropping `v_later` wrote
    * `fill->sync.dep[CDM].cut = fill` (self-cut). */
   struct hk_cs *v_reuse0 = record_render(&cmd);
   v_reuse0->sync.dep[HK_SYNC_CDM].cut = fill;
   struct hk_cs *v_reuse1 = record_render(&cmd);
   v_reuse1->sync.dep[HK_SYNC_CDM].cut = fill;
   hk_drop_deferred_clear_vdm(&cmd, v_reuse1);
   hk_drop_deferred_clear_vdm(&cmd, v_reuse0);
   assert(fill->sync.dep[HK_SYNC_VDM].cut == NULL);
   assert(fill->sync.dep[HK_SYNC_CDM].cut == c0);
   assert(fill->sync.dep[HK_SYNC_CDM].cut != fill);

   /* Resolve in a 2-CB submission and verify cdm_barrier < index. */
   struct hk_queue queue = {0};
   queue.sync.exact_prior = true;
   struct hk_cmd_buffer cb0 = {0};
   cb0.vk.base.device = &dev.vk;
   cb0.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cb0.vk.pool = &pool.vk;
   cb0.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cb0.control_streams);
   static uint8_t cb0_main[4096], cb0_stream[16384];
   cb0.uploader.main.map = cb0_main;
   cb0.uploader.main.capacity = sizeof(cb0_main);
   cb0.uploader.streams.map = cb0_stream;
   cb0.uploader.streams.capacity = sizeof(cb0_stream);
   struct hk_cs *cb0_cdm = hk_cmd_buffer_get_cs(&cb0, true);
   cb0_cdm->stats.cmds = 1;
   hk_cmd_buffer_end_compute(&cb0);

   struct hk_cmd_buffer *cbs[2] = {&cb0, &cmd};
   assert(hk_sync_resolve_submit(&queue, cbs, 2, false, false, 0, NULL));
   assert(fill->sync.resolved.index == 3);
   assert(fill->sync.resolved.barrier[HK_SYNC_CDM] == 2);
   assert(fill->sync.resolved.barrier[HK_SYNC_CDM] < fill->sync.resolved.index);

   /* 2. Selective flush (hk_flush_deferred_clears_for_compute): retain v_keep
    * while flushing v_f0 and v_f1 (with v_f1 waiting on v_f0 and v_keep
    * waiting on v_f1). Both the flushed fill and retained v_keep must have
    * their gfx_dep rewritten with zero dangling cuts. */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_recycle_for_cmd(&cmd, cs);
   }
   hk_sync_reset(&cmd);

   struct hk_cs *v_f0 = record_render(&cmd);
   struct hk_cs *v_f1 = record_render(&cmd);
   v_f1->sync.dep[HK_SYNC_VDM].cut = v_f0;
   struct hk_cs *v_keep = record_render(&cmd);
   v_keep->sync.dep[HK_SYNC_VDM].cut = v_f1;

   cmd.state.deferred_clear_count = 3;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &img_a,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v_f0,
      .from_gfx = true,
      .att_layout_only = false, /* flushed for compute */
   };
   cmd.state.deferred_clear[1] = (struct hk_deferred_clear){
      .image = &img_b,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v_f1,
      .from_gfx = true,
      .att_layout_only = false, /* flushed for compute */
      .gfx_dep = {{.cut = v_f0}, {0}},
   };
   cmd.state.deferred_clear[2] = (struct hk_deferred_clear){
      .image = &img_c,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v_keep,
      .from_gfx = true,
      .att_layout_only = true, /* retained across compute */
      .gfx_dep = {{.cut = v_f1}, {0}},
   };

   last_fill_cs = NULL;
   hk_flush_deferred_clears_for_compute(&cmd);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == v_keep);
   assert(cmd.state.deferred_clear[0].gfx_dep[HK_SYNC_VDM].cut == NULL);
   assert(last_fill_cs != NULL);
   assert(last_fill_cs->sync.dep[HK_SYNC_VDM].cut == NULL);

   /* 3. hk_take_deferred_clears_full(): a DC_LAZY non-VDM entry whose
    * gfx_dep[VDM].cut points at a DC_DROP_NOW VDM dropped in the same call
    * must have its gfx_dep rewritten before being copied to lazy_fills_out. */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_recycle_for_cmd(&cmd, cs);
   }
   hk_sync_reset(&cmd);
   cmd.state.deferred_clear_count = 0;

   struct hk_cs *v_drop = record_render(&cmd);
   cmd.state.deferred_clear_count = 2;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &img_a,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = v_drop,
      .from_gfx = true,
      .att_layout_only = true,
   };
   cmd.state.deferred_clear[1] = (struct hk_deferred_clear){
      .image = &img_b,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = NULL,
      .from_gfx = true,
      .gfx_dep = {{.cut = v_drop}, {0}},
   };

   VkRenderingAttachmentInfo take_atts[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_a),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_b),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   VkRenderingInfo take_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {1920, 1080}},
      .layerCount = 1,
      .colorAttachmentCount = 2,
      .pColorAttachments = take_atts,
   };
   VkRenderingInfo take_copy;
   VkRenderingAttachmentInfo take_col[HK_MAX_RTS], take_z, take_s;
   struct hk_lazy_clear_vdm_list lazy_list = {0};
   struct hk_deferred_clear lazy_fills[HK_MAX_DEFERRED_CLEARS];
   unsigned lazy_fill_count = 0;
   const VkRenderingInfo *taken = hk_take_deferred_clears_full(
      &cmd, &take_rp, &take_copy, take_col, &take_z, &take_s, &lazy_list,
      lazy_fills, &lazy_fill_count);
   assert(taken == &take_copy);
   assert(lazy_fill_count == 1);
   assert(lazy_fills[0].image == &img_b);
   assert(lazy_fills[0].gfx_dep[HK_SYNC_VDM].cut == NULL);

   /* 4. Belt-and-suspenders: resolve_submit_general() and
    * resolve_submit_single_stream() must clamp a self-cut (d.cut == cs) so
    * resolved cdm_barrier never equals or exceeds the stream's own index. */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_recycle_for_cmd(&cmd, cs);
   }
   hk_sync_reset(&cmd);
   struct hk_cs *self_cdm = hk_cmd_buffer_get_cs(&cmd, true);
   self_cdm->stats.cmds = 1;
   hk_cmd_buffer_end_compute(&cmd);
   self_cdm->sync.dep[HK_SYNC_CDM].cut = self_cdm;

   struct hk_queue q_single = {0};
   q_single.sync.exact_prior = true;
   struct hk_cmd_buffer *single_cbs[1] = {&cmd};
   assert(hk_sync_resolve_submit(&q_single, single_cbs, 1, false, false, 0,
                                 NULL));
   assert(self_cdm->sync.resolved.index == 1);
   assert(self_cdm->sync.resolved.barrier[HK_SYNC_CDM] ==
          DRM_ASAHI_BARRIER_NONE);

   struct hk_queue q_multi = {0};
   q_multi.sync.exact_prior = true;
   assert(hk_sync_resolve_submit(&q_multi, cbs, 2, false, false, 0, NULL));
   assert(self_cdm->sync.resolved.index == 2);
   assert(self_cdm->sync.resolved.barrier[HK_SYNC_CDM] ==
          DRM_ASAHI_BARRIER_NONE);

   list_for_each_entry_safe(struct hk_cs, cs, &cb0.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
}

static void
test_deferred_clear_uab_compute_vdm_retention(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   dev.dev.chip = AGX_CHIP_G16G;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   pool.vk.alloc = *vk_default_allocator();
   list_inithead(&pool.free_cs);

   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   hk_render_pack_reset(&cmd.render_pack);
   cmd.zclear.enabled = true;

   struct hk_device_memory local_mem = {0};
   const VkImageUsageFlags rt_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_STORAGE_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   struct hk_image img_a = make_clear_test_image(
      &local_mem, 0x10000000ULL, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, rt_usage, 0, 1,
      1);
   img_a.va_bind_tracked = true;
   img_a.has_va_alias = 0;
   img_a.g17p_storage_decomp = true;
   img_a.planes[0].layout.width_px = 1920;
   img_a.planes[0].layout.height_px = 1080;
   img_a.planes[0].layout.depth_px = 1;
   img_a.planes[0].layout.levels = 1;
   struct hk_image_view view_a = make_clear_test_view(
      &img_a, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   struct hk_image img_b = make_clear_test_image(
      &local_mem, 0x20000000ULL, 0x1000000ULL, 1920, 1080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, rt_usage, 0, 1,
      1);
   img_b.va_bind_tracked = true;
   img_b.has_va_alias = 0;
   img_b.g17p_storage_decomp = true;
   img_b.planes[0].layout.width_px = 1920;
   img_b.planes[0].layout.height_px = 1080;
   img_b.planes[0].layout.depth_px = 1;
   img_b.planes[0].layout.levels = 1;
   struct hk_image_view view_b = make_clear_test_view(
      &img_b, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   const uint64_t bloom_a = hk_image_att_bloom(&img_a.vk);
   const uint64_t bloom_b = hk_image_att_bloom(&img_b.vk);
   assert(bloom_a && bloom_a != UINT64_MAX);
   assert(bloom_b && bloom_b != UINT64_MAX);
   assert((bloom_a & bloom_b) == 0);

   struct hk_descriptor_set_layout layout_uab_ok = {
      .has_update_after_bind = true,
      .has_uab_cs_images = true,
      .has_uab_cs_img_update_unused = false,
   };
   struct hk_descriptor_set_layout layout_uab_uu = {
      .has_update_after_bind = true,
      .has_uab_cs_images = true,
      .has_uab_cs_img_update_unused = true,
   };
   struct hk_descriptor_set_layout layout_non_uab = {0};

   struct hk_descriptor_set set_uab_ok = {
      .layout = &layout_uab_ok,
      .alloc_id = 101,
      .uab_cs_img_bloom = 0,
      .uab_cs_img_gen = 0,
      .uab_cs_img_writers = 0,
      .uab_cs_img_unsafe = false,
      .has_alias_fd = false,
   };
   struct hk_descriptor_set set_hit_a = {
      .layout = &layout_non_uab,
      .cs_img_bloom = bloom_a,
      .cs_storage_img_bloom = bloom_a,
   };

   struct hk_shader cs_img = {
      .info = {
         .stage = MESA_SHADER_COMPUTE,
         .reads_images = true,
         .writes_images = true,
      },
   };

   VkImageMemoryBarrier2 end_rp_ibs[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_a),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_b),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
   };
   VkDependencyInfo end_rp_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 2,
      .pImageMemoryBarriers = end_rp_ibs,
   };

   /* 1. Positive: empty clear VDM for 2 g17p_storage_decomp RTs ->
    * SHADER_READ_ONLY_OPTIMAL -> eligible compute UAB set keeps v_clear
    * (zero LIBAGX_FILL_UINT4 fills), populates dead_clear with
    * uab_layout_hidden=true, feeds hk_cclear, and clears deferred_clear[]. */
   struct hk_cs *v_clear = record_render(&cmd);
   v_clear->cr.process_empty_tiles = true;
   v_clear->cr.width = 1920;
   v_clear->cr.height = 1080;
   v_clear->cr.layers = 1;
   v_clear->cr.whole_attachments = true;
   v_clear->area_origin_zero = true;
   v_clear->tib.nr_samples = 1;
   v_clear->g17p_pass_begins = true;
   v_clear->g17p_pass_ends = true;
   cmd.current_cs.gfx = v_clear;
   cmd.sync.pass_vdm = v_clear;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {1920, 1080}},
      .layer_count = 1,
      .color_att_count = 2,
      .color_att[0] = {
         .iview = &view_a,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
      .color_att[1] = {
         .iview = &view_b,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 2);

   hk_barrier_deferred_clears(&cmd, &end_rp_dep);
   hk_cclear_note_barrier(&cmd, &end_rp_dep);
   assert(cmd.cclear.att_only_expose_count == 2);
   assert(cmd.cclear.att_only_expose_flags[0] == 0);
   assert(cmd.cclear.att_only_expose_flags[1] == 0);

   cmd.state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
   cmd.state.cs.descriptors.sets[0] = &set_uab_ok;
   bool uab_ok = false;
   uint64_t uab_base = UINT64_MAX;
   const uint64_t b_uab = hk_deferred_clear_compute_dispatch_bloom_deferred(
      &cmd, &cs_img, &uab_ok, &uab_base);
   assert(b_uab == UINT64_MAX);
   assert(uab_ok);
   assert(uab_base == 0);

   fill_count = 0;
   last_fill_cs = NULL;
   cmd.state.deferred_clear_compute_bloom = b_uab;
   cmd.state.deferred_clear_compute_bloom_valid = true;
   cmd.state.deferred_clear_compute_bloom_uab_ok = uab_ok;
   cmd.state.deferred_clear_compute_bloom_uab_base = uab_base;
   hk_flush_deferred_clears_for_compute_no_carry(&cmd);
   cmd.state.deferred_clear_compute_bloom_valid = false;
   cmd.state.deferred_clear_compute_bloom_uab_ok = false;

   assert(fill_count == 0 && last_fill_cs == NULL);
   assert(cmd.state.deferred_clear_count == 0);
   assert(v_clear->dead_clear != NULL);
   assert(v_clear->dead_clear->plane_count == 2);
   assert(v_clear->dead_clear->planes[0].uab_layout_hidden);
   assert(v_clear->dead_clear->planes[1].uab_layout_hidden);
   assert(!v_clear->dead_clear->planes[0].general_layout);
   assert(!v_clear->dead_clear->planes[1].general_layout);
   assert(v_clear->dead_clear->planes[0].att_bloom == bloom_a);
   assert(v_clear->dead_clear->planes[1].att_bloom == bloom_b);
   assert(cmd.cclear.layer_count == 2);
   assert(cmd.cclear.layers[0].layout_hidden &&
          cmd.cclear.layers[1].layout_hidden);

   struct hk_cs *streams[4];
   unsigned n = 0;
   list_for_each_entry(struct hk_cs, it, &cmd.control_streams, node)
      streams[n++] = it;
   assert(n == 1 && streams[0] == v_clear);

   /* 2. Negative fail-closed cases: UPDATE_UNUSED_WHILE_PENDING, alloc_id=0,
    * has_alias_fd, uab_cs_img_unsafe, texel buffer, descriptor buffer, and
    * non-UAB sibling set hitting img_a must all fail closed and flush. */
   for (unsigned neg = 0; neg < 7; ++neg) {
      list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
         list_del(&cs->node);
         hk_cs_recycle_for_cmd(&cmd, cs);
      }
      hk_cclear_reset(&cmd);
      hk_sync_reset(&cmd);
      cmd.state.deferred_clear_count = 0;
      cmd.state.evicted_carry_clear_count = 0;

      struct hk_cs *vn = record_render(&cmd);
      vn->cr.process_empty_tiles = true;
      vn->cr.width = 1920;
      vn->cr.height = 1080;
      vn->cr.layers = 1;
      vn->cr.whole_attachments = true;
      vn->area_origin_zero = true;
      vn->tib.nr_samples = 1;
      vn->g17p_pass_begins = true;
      vn->g17p_pass_ends = true;
      cmd.current_cs.gfx = vn;
      cmd.sync.pass_vdm = vn;
      cmd.state.gfx.render = (struct hk_rendering_state){
         .area = {.offset = {0, 0}, .extent = {1920, 1080}},
         .layer_count = 1,
         .color_att_count = 2,
         .color_att[0] = {
            .iview = &view_a,
            .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .clear = true,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
         .color_att[1] = {
            .iview = &view_b,
            .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .clear = true,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      assert(!hk_optimize_empty_vdm(&cmd));
      cmd.current_cs.gfx = NULL;
      hk_barrier_deferred_clears(&cmd, &end_rp_dep);

      struct hk_descriptor_set neg_set = set_uab_ok;
      struct hk_shader neg_cs = cs_img;
      cmd.state.cs.descriptors.buffer_active = 0;
      cmd.state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd.state.cs.descriptors.sets[0] = &neg_set;

      if (neg == 0) {
         neg_set.layout = &layout_uab_uu;
      } else if (neg == 1) {
         neg_set.alloc_id = 0;
      } else if (neg == 2) {
         neg_set.has_alias_fd = true;
      } else if (neg == 3) {
         neg_set.uab_cs_img_unsafe = true;
      } else if (neg == 4) {
         neg_cs.info.reads_texel_buffers = true;
      } else if (neg == 5) {
         cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
      } else if (neg == 6) {
         cmd.state.cs.descriptors.bound_sets_mask =
            BITFIELD_BIT(0) | BITFIELD_BIT(1);
         cmd.state.cs.descriptors.sets[1] = &set_hit_a;
      }

      bool nu_ok = false;
      uint64_t nu_base = UINT64_MAX;
      const uint64_t nb = hk_deferred_clear_compute_dispatch_bloom_deferred(
         &cmd, &neg_cs, &nu_ok, &nu_base);
      assert(nb == UINT64_MAX);
      if (neg < 6)
         assert(!nu_ok);
      else
         assert(nu_ok && nu_base == bloom_a);

      fill_count = 0;
      cmd.state.deferred_clear_compute_bloom = nb;
      cmd.state.deferred_clear_compute_bloom_valid = true;
      cmd.state.deferred_clear_compute_bloom_uab_ok = nu_ok;
      cmd.state.deferred_clear_compute_bloom_uab_base = nu_base;
      hk_flush_deferred_clears_for_compute_no_carry(&cmd);
      cmd.state.deferred_clear_compute_bloom_valid = false;
      cmd.state.deferred_clear_compute_bloom_uab_ok = false;
      cmd.state.cs.descriptors.buffer_active = 0;

      assert(cmd.state.deferred_clear_count == 0);
      assert(fill_count == 2);
   }

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   hk_cclear_reset(&cmd);
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
}

int
main(void)
{
   test_query_after_clear(false, false);
   test_query_after_clear(true, false);
   test_query_after_clear(false, true);
   for (unsigned i = 0; i < 8; ++i)
      test_vertex_wait_after_clear(i & 1, i & 2, i & 4);
   test_pending_timestamp_before_query_reset(false);
   test_pending_timestamp_before_query_reset(true);
   test_oq_pending_after_clear();
   test_g18g_deferred_clear_and_empty_render();
   test_rphead_large_undef_alias_batch();
   test_empty_clear_pass_folding();
   test_pass_merge_clear_only_vdm_integration();
   test_local_att_narrowing_and_chaining();
   test_disjoint_multi_clear_accumulation();
   test_lazy_general_deferred_clear_vdm();
   test_compressed_clear_pass_stays_render(AGX_CHIP_G17P);
   test_compressed_clear_pass_stays_render(AGX_CHIP_G17G);
   test_compressed_clear_pass_stays_render(AGX_CHIP_G17S);
   test_compressed_clear_pass_stays_render(AGX_CHIP_G18G);
   test_pending_z_store_hold_buffer_hardening();
   test_lazy_general_non_vdm_deferred_clear();
   test_barrier_pending_z_store();
   test_coalesce_deferred_clear_vdms();
   test_large_clear_kept_vdm_becomes_fill();
   test_cross_cb_end_keep_vdm_and_cclear();
   test_empty_pass_unstored_clear_elision();
   test_defer_clear_subresource();
   test_msaa_deferred_clear_and_resolve_absorption();
   test_deferred_color_restore(false, 0, 0);
   test_deferred_color_restore(false, 1, 0);
   test_deferred_color_restore(true, 0, 0);
   test_deferred_color_restore(false, 0, 1);
   test_deferred_color_restore(false, 1, HK_SYNC_STAMP_COPIES);
   test_carry_non_att_visible_deferred_clears();
   test_in_place_coalesce_vdm_run();
   test_deferred_clear_retain_across_compute_and_non_aliased_barriers();
   test_deferred_clear_retain_non_att_visible_across_disjoint_compute();
   test_render_pack_end_cmd_deferred_barrier_folds();
   test_unkeep_deferred_clear_vdms_rewrites_gfx_dep();
   test_deferred_clear_uab_compute_vdm_retention();
   return 0;
}
