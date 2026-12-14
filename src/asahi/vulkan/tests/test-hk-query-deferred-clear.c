/* SPDX-License-Identifier: MIT */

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
 * compute stream before acquiring the query stream.
 */
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier, enum libagx_program idx,
                                void *data, size_t data_size);

static struct hk_cs *last_fill_cs;

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   assert(idx == LIBAGX_FILL_UINT4);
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
   struct hk_image images[2] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      struct hk_image *img = &images[i];
      img->vk.image_type = VK_IMAGE_TYPE_2D;
      img->vk.extent = (VkExtent3D){4, 4, 1};
      img->vk.array_layers = img->vk.mip_levels = 1;
      img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img->plane_count = 1;
      img->planes[0].layout = (struct ail_layout){
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .tiling = AIL_TILING_TWIDDLED,
         .sample_count_sa = 1,
         .layer_stride_B = 64,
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

   assert(queue.sync.submitted[HK_SYNC_VDM] == (unsigned)preceding_render);
   assert(queue.sync.submitted[HK_SYNC_CDM] == ARRAY_SIZE(images) + 1);
   assert(query->sync.resolved.barrier[HK_SYNC_VDM] ==
          (render ? render->sync.resolved.index : DRM_ASAHI_BARRIER_NONE));
   assert(query->sync.dep[HK_SYNC_VDM].cut == render);
   assert(query->sync.resolved.barrier[HK_SYNC_CDM] == ARRAY_SIZE(images));

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   assert(list_is_empty(&pool.free_cs));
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

   hk_pass_merge_unified_ext_set_for_test(1);

   /* 1. Intra-CB hk_m5_pass_merge_barrier: unrelated local image barrier keeps
    * att_available=false while still setting ordered=true; overlapping alias,
    * external image, global memory barrier, and escape hatch set att_available=true. */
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

   /* Escape hatch HK_PASS_MERGE_UNIFIED_EXT=0 restores att_available=true on unrelated image. */
   hk_pass_merge_unified_ext_set_for_test(0);
   cmd.pass_merge.ordered = false;
   cmd.pass_merge.att_available = false;
   hk_m5_pass_merge_barrier(&cmd, &dep_img);
   assert(cmd.pass_merge.valid && cmd.pass_merge.ordered &&
          cmd.pass_merge.att_available);
   hk_pass_merge_unified_ext_set_for_test(1);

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

int
main(void)
{
   test_query_after_clear(false, false);
   test_query_after_clear(true, false);
   test_query_after_clear(false, true);
   test_pending_timestamp_before_query_reset(false);
   test_pending_timestamp_before_query_reset(true);
   test_g18g_deferred_clear_and_empty_render();
   test_rphead_large_undef_alias_batch();
   test_empty_clear_pass_folding();
   test_pass_merge_clear_only_vdm_integration();
   return 0;
}
