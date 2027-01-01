/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "aurora/compiler/agx_nir_texture.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_device_aurora.h"
#include "agx_pack.h"
#include "hk_agx3b_meta_copy_core.h"
#include "hk_buffer.h"
#include "hk_buffer_view.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_fs2cs.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "libagx_shaders.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_meta.h"

static unsigned precomp_dispatches;
static unsigned agx2_compute_dispatches;
static unsigned pbe_buffer_view_calls;
static unsigned agx2_bind_gfx_calls;
static unsigned vk_meta_copy_image_gfx_calls;
static struct vk_meta_copy_image_properties last_copy_image_dst_props;
static unsigned vk_meta_copy_buf2img_gfx_calls;
static unsigned vk_meta_resolve_calls;
static unsigned vk_meta_blit_calls;
static uint32_t last_copy_image_blocksize_B;
static enum agx_barrier last_copy_image_barrier;
static unsigned last_copy_image_idx;
static struct agx_grid last_copy_image_grid;
static struct libagx_copy_image_args last_copy_image_args;
static unsigned copy_image_dispatches;
static enum agx_barrier last_copy_uint4_barrier;
static struct agx_grid last_copy_uint4_grid;
static struct libagx_copy_uint4_args last_copy_uint4_args;
static unsigned copy_uint4_dispatches;
static struct libagx_resolve_unorm8x4_args last_resolve_unorm8x4_args;
static unsigned resolve_unorm8x4_dispatches;
static uint32_t last_dispatch_groups[3];
static bool last_dispatch_meta_overlap;
static uint32_t last_push_size;
static uint8_t last_push_bytes[64];
static uint32_t last_meta_key_size;
static uint8_t last_meta_key_bytes[64];

static bool
last_meta_key_equals(const char *str)
{
   const size_t sz = strlen(str) + 1;
   return last_meta_key_size == sz &&
          sz <= sizeof(last_meta_key_bytes) &&
          memcmp(last_meta_key_bytes, str, sz) == 0;
}

struct recorded_fill_dispatch {
   struct agx_grid grid;
   enum agx_barrier barrier;
   struct libagx_fill_uint4_args args;
};

struct recorded_fast_clear_dispatch {
   struct agx_grid grid;
   enum agx_barrier barrier;
   struct libagx_fast_clear_args args;
};

struct recorded_precomp_launch {
   unsigned idx;
   enum agx_barrier barrier;
   bool xfer_global_store;
   bool meta_overlap;
   bool overlap_was_open;
   bool agx2_barrier_was_pending;
   struct agx_grid grid;
   uint16_t tile_x_off;
   uint16_t tile_y_off;
   uint16_t rect_w_tl;
   uint16_t rect_h_tl;
};

struct recorded_compute_dispatch {
   uint32_t groups[3];
   bool meta_overlap;
};

struct recorded_copy_image_launch {
   unsigned idx;
   enum agx_barrier barrier;
   struct agx_grid grid;
   struct libagx_copy_image_args args;
};

static struct recorded_fill_dispatch fill_dispatches[64];
static unsigned fill_dispatch_count;
static struct recorded_fast_clear_dispatch fast_clear_dispatches[64];
static unsigned fast_clear_dispatch_count;
static struct recorded_precomp_launch precomp_launches[64];
static unsigned precomp_launch_count;
static struct libagx_copy_solid_tiles_args last_copy_solid_args;
static struct recorded_compute_dispatch compute_dispatches[64];
static unsigned compute_dispatch_count;
static struct recorded_copy_image_launch copy_image_launches[64];
static unsigned copy_image_launch_count;
static unsigned stub_pipeline_barrier_calls;
static bool simulate_cs_overlap;

uint64_t __wrap_vk_meta_lookup_object(struct vk_meta_device *meta,
                                      VkObjectType obj_type,
                                      const void *key_data, size_t key_size);
VkResult __wrap_vk_meta_create_image_view(struct vk_command_buffer *cmd,
                                          struct vk_meta_device *meta,
                                          const VkImageViewCreateInfo *info,
                                          VkImageView *image_view_out);

void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier, unsigned idx,
                                void *data, size_t data_size);
void __wrap_vk_meta_copy_image(
   struct vk_command_buffer *cmd, struct vk_meta_device *meta,
   const VkCopyImageInfo2 *info,
   const struct vk_meta_copy_image_properties *src_props,
   const struct vk_meta_copy_image_properties *dst_props,
   VkPipelineBindPoint bind_point);
void __wrap_vk_meta_copy_buffer_to_image(
   struct vk_command_buffer *cmd, struct vk_meta_device *meta,
   const VkCopyBufferToImageInfo2 *info,
   const struct vk_meta_copy_image_properties *img_props,
   VkPipelineBindPoint bind_point);
void __wrap_vk_meta_resolve_image2(struct vk_command_buffer *cmd,
                                   struct vk_meta_device *meta,
                                   const VkResolveImageInfo2 *resolve);
void __wrap_vk_meta_blit_image2(struct vk_command_buffer *cmd,
                                struct vk_meta_device *meta,
                                const VkBlitImageInfo2 *blit);
void __wrap_vk_meta_copy_buffer_addresses(struct vk_command_buffer *cmd,
                                          struct vk_meta_device *meta,
                                          uint64_t src_addr, uint64_t dst_addr,
                                          uint64_t size);
VkResult __wrap_vk_meta_get_pipeline_layout(
   struct vk_device *device, struct vk_meta_device *meta,
   const VkDescriptorSetLayoutCreateInfo *desc_info,
   const VkPushConstantRange *push_range, const void *key_data,
   size_t key_size, VkPipelineLayout *layout_out);

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, unsigned idx,
                           void *data, size_t data_size)
{
   if (idx == LIBAGX_AGX3_DECOMPRESS(0, 0)) {
      assert(!cmd->tiled_upload_pending.count);
      assert(!cmd->copy_pending.batch.count);
   }
   bool overlap_was_open = false;
   bool agx2_barrier_was_pending = false;
   if (simulate_cs_overlap && cmd->current_cs.cs) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      struct hk_cs *cs = cmd->current_cs.cs;
      if (agx_chip_command_stream_generation(dev->dev.chip) ==
          AGX_CS_GENERATION_AGX2) {
         agx2_barrier_was_pending = cmd->state.cs.cdm_barrier_pending;
         cmd->state.cs.cdm_barrier_pending = false;
         cmd->state.cs.cdm_barrier_full_needed = false;
         cmd->state.cs.cdm_barrier_war_only = false;
         cs->cdm_flush_pending =
            (barrier & AGX_BARRIER_OVERLAP) && !(barrier & AGX_BARRIER_ALL) &&
            !HK_PERF(dev, FULLCDMBARRIER);
      } else {
         overlap_was_open = cs->overlap_precomp_end &&
                            cs->current == cs->overlap_precomp_end;
         cs->current = (uint8_t *)cs->current + 4;
         const bool can_overlap =
            (barrier & AGX_BARRIER_OVERLAP) && !(barrier & AGX_BARRIER_ALL) &&
            !HK_PERF(dev, FULLCDMBARRIER) &&
            agx_chip_elide_app_dispatch_barrier(dev->dev.chip);
         cs->overlap_precomp_end = can_overlap ? cs->current : NULL;
      }
   }
   if (precomp_launch_count < ARRAY_SIZE(precomp_launches)) {
      uint16_t tile_x_off = 0, tile_y_off = 0, rect_w_tl = 0, rect_h_tl = 0;
      if (data && data_size == sizeof(struct libagx_agx3_decompress_args) &&
          (idx == LIBAGX_AGX3_DECOMPRESS(0, 0) ||
           idx == LIBAGX_AGX3_DECOMPRESS(0, 1) ||
           idx == LIBAGX_AGX3_DECOMPRESS(1, 0) ||
           idx == LIBAGX_AGX3_DECOMPRESS(1, 1) ||
           idx == LIBAGX_AGX3_DECOMPRESS(2, 0) ||
           idx == LIBAGX_AGX3_DECOMPRESS(2, 1))) {
         const struct libagx_agx3_decompress_args *a = data;
         tile_x_off = a->tile_x_off;
         tile_y_off = a->tile_y_off;
         rect_w_tl = grid.count[0] / 32;
         rect_h_tl = grid.count[1];
      } else if (data &&
                 data_size ==
                    sizeof(struct libagx_agx3_reset_compression_metadata_args) &&
                 (idx == LIBAGX_AGX3_RESET_COMPRESSION_METADATA(0, 0) ||
                  idx == LIBAGX_AGX3_RESET_COMPRESSION_METADATA(0, 1) ||
                  idx == LIBAGX_AGX3_RESET_COMPRESSION_METADATA(1, 0) ||
                  idx == LIBAGX_AGX3_RESET_COMPRESSION_METADATA(1, 1) ||
                  idx == LIBAGX_AGX3_RESET_COMPRESSION_METADATA(2, 0) ||
                  idx == LIBAGX_AGX3_RESET_COMPRESSION_METADATA(2, 1))) {
         const struct libagx_agx3_reset_compression_metadata_args *a = data;
         tile_x_off = a->tile_x_off;
         tile_y_off = a->tile_y_off;
         rect_w_tl = a->rect_width_tl;
         rect_h_tl = a->rect_height_tl;
      } else if (data &&
                 data_size ==
                    sizeof(struct libagx_reset_compression_metadata_args) &&
                 (idx == LIBAGX_RESET_COMPRESSION_METADATA(0) ||
                  idx == LIBAGX_RESET_COMPRESSION_METADATA(1))) {
         const struct libagx_reset_compression_metadata_args *a = data;
         tile_x_off = a->tile_x_off;
         tile_y_off = a->tile_y_off;
         rect_w_tl = a->rect_width_tl;
         rect_h_tl = a->rect_height_tl;
      }
      precomp_launches[precomp_launch_count] = (struct recorded_precomp_launch){
         .idx = idx,
         .barrier = barrier,
         .xfer_global_store = cmd->state.xfer_global_store_recording,
         .meta_overlap = cmd->state.meta_overlap,
         .overlap_was_open = overlap_was_open,
         .agx2_barrier_was_pending = agx2_barrier_was_pending,
         .grid = grid,
         .tile_x_off = tile_x_off,
         .tile_y_off = tile_y_off,
         .rect_w_tl = rect_w_tl,
         .rect_h_tl = rect_h_tl,
      };
   }
   precomp_launch_count++;
   precomp_dispatches++;
   if (data && data_size == sizeof(struct libagx_copy_image_args)) {
      const struct libagx_copy_image_args *args = data;
      last_copy_image_blocksize_B = args->blocksize_B;
      last_copy_image_barrier = barrier;
      last_copy_image_idx = idx;
      last_copy_image_grid = grid;
      last_copy_image_args = *args;
      if (copy_image_launch_count < ARRAY_SIZE(copy_image_launches)) {
         copy_image_launches[copy_image_launch_count] =
            (struct recorded_copy_image_launch){
               .idx = idx,
               .barrier = barrier,
               .grid = grid,
               .args = *args,
            };
      }
      copy_image_launch_count++;
      copy_image_dispatches++;
   } else if (idx == LIBAGX_COPY_SOLID_TILES && data &&
              data_size == sizeof(last_copy_solid_args)) {
      memcpy(&last_copy_solid_args, data, data_size);
   } else if (idx == LIBAGX_COPY_UINT4 && data &&
              data_size == sizeof(struct libagx_copy_uint4_args)) {
      last_copy_uint4_barrier = barrier;
      last_copy_uint4_grid = grid;
      memcpy(&last_copy_uint4_args, data, data_size);
      copy_uint4_dispatches++;
   } else if (idx == LIBAGX_RESOLVE_UNORM8X4 && data &&
              data_size == sizeof(struct libagx_resolve_unorm8x4_args)) {
      memcpy(&last_resolve_unorm8x4_args, data, data_size);
      resolve_unorm8x4_dispatches++;
   } else if (idx == LIBAGX_FILL_UINT4 && data &&
              data_size == sizeof(struct libagx_fill_uint4_args)) {
      if (fill_dispatch_count < ARRAY_SIZE(fill_dispatches)) {
         fill_dispatches[fill_dispatch_count].grid = grid;
         fill_dispatches[fill_dispatch_count].barrier = barrier;
         memcpy(&fill_dispatches[fill_dispatch_count].args, data, data_size);
      }
      fill_dispatch_count++;
   } else if (data && data_size == sizeof(struct libagx_fast_clear_args)) {
      if (fast_clear_dispatch_count < ARRAY_SIZE(fast_clear_dispatches)) {
         fast_clear_dispatches[fast_clear_dispatch_count].grid = grid;
         fast_clear_dispatches[fast_clear_dispatch_count].barrier = barrier;
         memcpy(&fast_clear_dispatches[fast_clear_dispatch_count].args, data,
                data_size);
      }
      fast_clear_dispatch_count++;
   }
}

void
__wrap_vk_meta_copy_image(struct vk_command_buffer *cmd,
                          struct vk_meta_device *meta,
                          const VkCopyImageInfo2 *info,
                          const struct vk_meta_copy_image_properties *src_props,
                          const struct vk_meta_copy_image_properties *dst_props,
                          VkPipelineBindPoint bind_point)
{
   (void)cmd;
   (void)meta;
   (void)info;
   (void)src_props;
   if (dst_props)
      last_copy_image_dst_props = *dst_props;
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
      vk_meta_copy_image_gfx_calls++;
}

void
__wrap_vk_meta_copy_buffer_to_image(
   struct vk_command_buffer *cmd, struct vk_meta_device *meta,
   const VkCopyBufferToImageInfo2 *info,
   const struct vk_meta_copy_image_properties *img_props,
   VkPipelineBindPoint bind_point)
{
   (void)cmd;
   (void)meta;
   (void)info;
   (void)img_props;
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
      vk_meta_copy_buf2img_gfx_calls++;
}

void
__wrap_vk_meta_resolve_image2(struct vk_command_buffer *cmd,
                              struct vk_meta_device *meta,
                              const VkResolveImageInfo2 *resolve)
{
   (void)cmd;
   (void)meta;
   (void)resolve;
   vk_meta_resolve_calls++;
}

void
__wrap_vk_meta_blit_image2(struct vk_command_buffer *cmd,
                           struct vk_meta_device *meta,
                           const VkBlitImageInfo2 *blit)
{
   (void)cmd;
   (void)meta;
   (void)blit;
   vk_meta_blit_calls++;
}

void
__wrap_vk_meta_copy_buffer_addresses(struct vk_command_buffer *cmd,
                                     struct vk_meta_device *meta,
                                     uint64_t src_addr, uint64_t dst_addr,
                                     uint64_t size)
{
   (void)cmd;
   (void)meta;
   (void)src_addr;
   (void)dst_addr;
   (void)size;
   precomp_dispatches++;
}

/* The batched copy kernel's region table: the command buffer here has no
 * memory, and the stubbed dispatch reads nothing. */
uint64_t __wrap_hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                               uint32_t size, uint32_t alignment);
uint64_t
__wrap_hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                      uint32_t size, uint32_t alignment)
{
   (void)cmd;
   (void)data;
   (void)size;
   (void)alignment;
   return 0x7000000000ull;
}

VkResult
__wrap_vk_meta_get_pipeline_layout(
   struct vk_device *device, struct vk_meta_device *meta,
   const VkDescriptorSetLayoutCreateInfo *desc_info,
   const VkPushConstantRange *push_range, const void *key_data,
   size_t key_size, VkPipelineLayout *layout_out)
{
   (void)device;
   (void)meta;
   (void)desc_info;
   (void)push_range;
   last_meta_key_size = key_size;
   if (key_data && key_size <= sizeof(last_meta_key_bytes))
      memcpy(last_meta_key_bytes, key_data, key_size);
   *layout_out = (VkPipelineLayout)(uintptr_t)1;
   return VK_SUCCESS;
}

uint64_t
__wrap_vk_meta_lookup_object(struct vk_meta_device *meta,
                             VkObjectType obj_type,
                             const void *key_data, size_t key_size)
{
   (void)meta;
   (void)obj_type;
   (void)key_data;
   (void)key_size;
   return 1;
}

VkResult
__wrap_vk_meta_create_image_view(struct vk_command_buffer *cmd,
                                 struct vk_meta_device *meta,
                                 const VkImageViewCreateInfo *info,
                                 VkImageView *image_view_out)
{
   (void)cmd;
   (void)meta;
   (void)info;
   *image_view_out = (VkImageView)(uintptr_t)1;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_bind_pipeline(VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                       VkPipeline pipeline)
{
   (void)cmd;
   (void)pipeline;
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
      agx2_bind_gfx_calls++;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_push_descriptor_set(VkCommandBuffer cmd,
                             VkPipelineBindPoint bind_point,
                             VkPipelineLayout layout, uint32_t set,
                             uint32_t write_count,
                             const VkWriteDescriptorSet *writes)
{
   (void)cmd;
   (void)layout;
   (void)set;
   (void)write_count;
   (void)writes;
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
      agx2_bind_gfx_calls++;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_push_constants(VkCommandBuffer cmd, VkPipelineLayout layout,
                        VkShaderStageFlags stages, uint32_t offset,
                        uint32_t size, const void *values)
{
   (void)cmd;
   (void)layout;
   (void)stages;
   (void)offset;
   last_push_size = size;
   if (values && size <= sizeof(last_push_bytes))
      memcpy(last_push_bytes, values, size);
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_dispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
   VK_FROM_HANDLE(hk_cmd_buffer, hcmd, cmd);
   last_dispatch_groups[0] = x;
   last_dispatch_groups[1] = y;
   last_dispatch_groups[2] = z;
   last_dispatch_meta_overlap = hcmd->state.meta_overlap;
   if (compute_dispatch_count < ARRAY_SIZE(compute_dispatches)) {
      compute_dispatches[compute_dispatch_count++] =
         (struct recorded_compute_dispatch){
            .groups = {x, y, z},
            .meta_overlap = hcmd->state.meta_overlap,
         };
   }
   agx2_compute_dispatches++;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_pipeline_barrier2(VkCommandBuffer cmd,
                           const VkDependencyInfo *pDependencyInfo)
{
   (void)cmd;
   (void)pDependencyInfo;
   stub_pipeline_barrier_calls++;
}

static VKAPI_ATTR VkResult VKAPI_CALL
stub_create_buffer_view(VkDevice _device,
                        const VkBufferViewCreateInfo *info,
                        const VkAllocationCallbacks *alloc,
                        VkBufferView *view_out)
{
   (void)alloc;
   VK_FROM_HANDLE(hk_device, dev, _device);
   VK_FROM_HANDLE(hk_buffer, buf, info->buffer);
   struct hk_buffer_view *view = calloc(1, sizeof(*view));
   assert(view != NULL);
   vk_object_base_init(&dev->vk, &view->vk.base, VK_OBJECT_TYPE_BUFFER_VIEW);
   assert(info->format == VK_FORMAT_R32G32B32A32_UINT);
   struct AGX_PBE semantic = {AGX_PBE_header};
   semantic.dimension = AGX_TEXTURE_DIMENSION_2D;
   semantic.layout = AGX_LAYOUT_LINEAR;
   semantic.channels = AGX_CHANNELS_R32G32B32A32;
   semantic.type = AGX_TEXTURE_TYPE_UINT;
   semantic.swizzle_r = 0;
   semantic.swizzle_g = 1;
   semantic.swizzle_b = 2;
   semantic.swizzle_a = 3;
   semantic.buffer = buf->vk.device_address + info->offset;
   semantic.width = AGX_TEXTURE_BUFFER_WIDTH;
   semantic.height = DIV_ROUND_UP(info->range / 16, AGX_TEXTURE_BUFFER_WIDTH);
   semantic.stride = AGX_TEXTURE_BUFFER_WIDTH * 16 - 4;
   semantic.layers = 1;
   semantic.levels = 1;
   const unsigned gen = agx_chip_descriptor_generation(dev->dev.chip);
   assert(hk_pack_native_pbe(gen, &view->pbe, &semantic));
   pbe_buffer_view_calls++;
   *view_out = hk_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
stub_destroy_buffer_view(VkDevice _device, VkBufferView _view,
                         const VkAllocationCallbacks *alloc)
{
   (void)_device;
   (void)alloc;
   VK_FROM_HANDLE(hk_buffer_view, view, _view);
   if (view) {
      vk_object_base_finish(&view->vk.base);
      free(view);
   }
}

static void
reset_counters(void)
{
   precomp_dispatches = 0;
   agx2_compute_dispatches = 0;
   pbe_buffer_view_calls = 0;
   agx2_bind_gfx_calls = 0;
   vk_meta_copy_image_gfx_calls = 0;
   vk_meta_copy_buf2img_gfx_calls = 0;
   vk_meta_resolve_calls = 0;
   vk_meta_blit_calls = 0;
   last_copy_image_blocksize_B = 0;
   last_copy_image_barrier = AGX_BARRIER_NONE;
   last_copy_image_idx = 0;
   memset(&last_copy_image_grid, 0, sizeof(last_copy_image_grid));
   memset(&last_copy_image_args, 0, sizeof(last_copy_image_args));
   copy_image_dispatches = 0;
   last_copy_uint4_barrier = AGX_BARRIER_NONE;
   copy_uint4_dispatches = 0;
   memset(&last_resolve_unorm8x4_args, 0, sizeof(last_resolve_unorm8x4_args));
   resolve_unorm8x4_dispatches = 0;
   fill_dispatch_count = 0;
   fast_clear_dispatch_count = 0;
   precomp_launch_count = 0;
   compute_dispatch_count = 0;
   copy_image_launch_count = 0;
   stub_pipeline_barrier_calls = 0;
   memset(last_dispatch_groups, 0, sizeof(last_dispatch_groups));
   last_dispatch_meta_overlap = false;
   last_push_size = 0;
   memset(last_push_bytes, 0, sizeof(last_push_bytes));
   last_meta_key_size = 0;
   memset(last_meta_key_bytes, 0, sizeof(last_meta_key_bytes));
}

static void
init_cmd(struct hk_cmd_buffer *cmd, struct hk_cmd_pool *pool,
         struct hk_device *dev)
{
   memset(cmd, 0, sizeof(*cmd));
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.pool = &pool->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->vk.record_result = VK_SUCCESS;
   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;
   list_inithead(&cmd->control_streams);
   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;
}

static struct hk_image *
create_bound_image(struct hk_device *dev, VkFormat format,
                   VkSampleCountFlagBits samples, uint32_t width,
                   uint32_t height, uint64_t fake_va)
{
   const bool ds = vk_format_is_depth_or_stencil(format);
   VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = { width, height, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = (ds ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                   : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage handle = VK_NULL_HANDLE;
   assert(hk_CreateImage(hk_device_to_handle(dev), &info, NULL, &handle) ==
          VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(handle);
   for (unsigned p = 0; p < img->plane_count; ++p) {
      assert(!img->planes[p].layout.compressed);
      img->planes[p].addr = fake_va + (uint64_t)p * 0x1000000ull;
   }
   return img;
}

static void
test_chip(enum agx_chip chip)
{
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = chip;
   pdev->dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_ONLY;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
   pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
   const VkSampleCountFlags sc =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT |
      (agx_chip_g17_m5(chip) ? VK_SAMPLE_COUNT_8_BIT : 0);
   pdev->vk.properties.framebufferColorSampleCounts = sc;
   pdev->vk.properties.framebufferDepthSampleCounts = sc;
   pdev->vk.properties.framebufferStencilSampleCounts = sc;

   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
   dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
   dev->vk.dispatch_table.CmdPushDescriptorSetKHR = stub_cmd_push_descriptor_set;
   dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
   dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
   dev->dev = pdev->dev;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   assert(hk_device_init_meta(dev) == VK_SUCCESS);
   VkDevice device = hk_device_to_handle(dev);

   /* 1. Single-sample buffer-to-image upload stays on compute (never gfx). */
   struct hk_buffer src_buf = {0};
   vk_object_base_init(&dev->vk, &src_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   src_buf.vk.size = 64 * 64 * 4;
   src_buf.vk.device_address = 0x10000000ull;

   struct hk_image *img_1x =
      create_bound_image(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                         64, 64, 0x20000000ull);
   VkBufferImageCopy2 b2i_region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .imageExtent = { 64, 64, 1 },
   };
   VkCopyBufferToImageInfo2 b2i_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = hk_buffer_to_handle(&src_buf),
      .dstImage = hk_image_to_handle(img_1x),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &b2i_region,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_info);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(vk_meta_copy_buf2img_gfx_calls == 0);
   assert(agx2_bind_gfx_calls == 0);
   if (agx_chip_agx3_path(chip))
      assert(precomp_dispatches >= 1);
   else
      assert(agx2_compute_dispatches >= 1);

   /* 2. Multisample image copies (including wide formats > 16 B/px and 8x on
    * M5) use compute and never attempt a graphics render pass. Test partial
    * rects so libagx_copy_image exercises raw_block_size_B directly. */
   const struct {
      VkFormat format;
      VkSampleCountFlagBits samples;
      VkImageAspectFlags aspect;
      uint32_t expected_block_B;
   } copy_cases[] = {
      { VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_2_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 8 },
      { VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 16 },
      { VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_8_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 32 },
      { VK_FORMAT_R16G16B16A16_SFLOAT, VK_SAMPLE_COUNT_4_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 32 },
      { VK_FORMAT_R32G32B32A32_SFLOAT, VK_SAMPLE_COUNT_2_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 32 },
      { VK_FORMAT_R32G32B32A32_SFLOAT, VK_SAMPLE_COUNT_4_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 64 },
      { VK_FORMAT_R32G32B32A32_SFLOAT, VK_SAMPLE_COUNT_8_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 128 },
      { VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT, 16 },
      { VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_8_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT, 32 },
      { VK_FORMAT_D32_SFLOAT_S8_UINT, VK_SAMPLE_COUNT_4_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 4 },
      { VK_FORMAT_D32_SFLOAT_S8_UINT, VK_SAMPLE_COUNT_8_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 8 },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(copy_cases); ++i) {
      if (copy_cases[i].samples == VK_SAMPLE_COUNT_8_BIT &&
          !agx_chip_g17_m5(chip))
         continue;

      struct hk_image *src_ms = create_bound_image(
         dev, copy_cases[i].format, copy_cases[i].samples, 32, 32,
         0x30000000ull);
      struct hk_image *dst_ms = create_bound_image(
         dev, copy_cases[i].format, copy_cases[i].samples, 32, 32,
         0x40000000ull);

      /* Partial copy (16x16 out of 32x32) exercises per-element raw copy. */
      VkImageCopy2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {
            .aspectMask = copy_cases[i].aspect,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
         .srcOffset = { 4, 4, 0 },
         .dstSubresource = {
            .aspectMask = copy_cases[i].aspect,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
         .dstOffset = { 8, 8, 0 },
         .extent = { 16, 16, 1 },
      };
      VkCopyImageInfo2 copy_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(src_ms),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(dst_ms),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };

      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &copy_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_copy_image_gfx_calls == 0);
      assert(agx2_bind_gfx_calls == 0);
      if (agx_chip_agx3_path(chip)) {
         assert(precomp_dispatches >= 1);
         assert(last_copy_image_blocksize_B == copy_cases[i].expected_block_B);
         assert(last_copy_image_barrier == AGX_BARRIER_OVERLAP);
      } else {
         assert(agx2_compute_dispatches >= 1);
      }

      /* Whole-slice copy also uses compute (libagx_copy_uint4 on AGX3). */
      region.srcOffset = (VkOffset3D){ 0, 0, 0 };
      region.dstOffset = (VkOffset3D){ 0, 0, 0 };
      region.extent = (VkExtent3D){ 32, 32, 1 };
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &copy_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_copy_image_gfx_calls == 0);
      assert(agx2_bind_gfx_calls == 0);
      if (agx_chip_agx3_path(chip)) {
         assert(precomp_dispatches >= 1 || agx2_compute_dispatches >= 1);
         if (copy_uint4_dispatches > 0) {
            assert(last_copy_uint4_barrier == AGX_BARRIER_OVERLAP);
            assert(last_copy_uint4_args.count_uint4 > 0);
            assert(last_copy_uint4_grid.count[0] ==
                   agx_copy_uint4_threads_x(last_copy_uint4_args.count_uint4));
         }
      } else {
         assert(agx2_compute_dispatches >= 1);
      }

      hk_DestroyImage(device, hk_image_to_handle(src_ms), NULL);
      hk_DestroyImage(device, hk_image_to_handle(dst_ms), NULL);
   }

   /* 3. Resolve: compute-safe UNORM8x4 resolve works across all GPU families
    * (AGX2, AGX3B, M5/AGX3C, M6/AGX3D) and channel-order variants
    * (RGBA8/BGRA8/ABGR8 UNORM); sRGB and non-UNORM8x4 formats that require a
    * graphics render pass fail closed without entering graphics. */
   struct hk_image *ms4_unorm =
      create_bound_image(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT,
                         32, 32, 0x50000000ull);
   struct hk_image *res_unorm =
      create_bound_image(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                         32, 32, 0x52000000ull);
   VkImageResolve2 res_region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
      .srcSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .dstSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .extent = { 32, 32, 1 },
   };
   VkResolveImageInfo2 res_info = {
      .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
      .srcImage = hk_image_to_handle(ms4_unorm),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = hk_image_to_handle(res_unorm),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &res_region,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
   assert(vk_meta_resolve_calls == 0);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(precomp_dispatches == 1);

   /* BGRA8_UNORM (2x) and A8B8G8R8_UNORM_PACK32 (4x) share byte-order-agnostic
    * UNORM8 averaging across all GPU families. */
   struct hk_image *ms2_bgra =
      create_bound_image(dev, VK_FORMAT_B8G8R8A8_UNORM, VK_SAMPLE_COUNT_2_BIT,
                         32, 32, 0x58000000ull);
   struct hk_image *res_bgra =
      create_bound_image(dev, VK_FORMAT_B8G8R8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                         32, 32, 0x5a000000ull);
   res_info.srcImage = hk_image_to_handle(ms2_bgra);
   res_info.dstImage = hk_image_to_handle(res_bgra);
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
   assert(vk_meta_resolve_calls == 0);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(precomp_dispatches == 1);

   struct hk_image *ms4_abgr =
      create_bound_image(dev, VK_FORMAT_A8B8G8R8_UNORM_PACK32,
                         VK_SAMPLE_COUNT_4_BIT, 32, 32, 0x5c000000ull);
   struct hk_image *res_abgr =
      create_bound_image(dev, VK_FORMAT_A8B8G8R8_UNORM_PACK32,
                         VK_SAMPLE_COUNT_1_BIT, 32, 32, 0x5e000000ull);
   res_info.srcImage = hk_image_to_handle(ms4_abgr);
   res_info.dstImage = hk_image_to_handle(res_abgr);
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
   assert(vk_meta_resolve_calls == 0);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(precomp_dispatches == 1);

   /* sRGB resolve averages in linear space and must never take the raw UNORM8
    * path. */
   struct hk_image *ms4_srgb =
      create_bound_image(dev, VK_FORMAT_R8G8B8A8_SRGB, VK_SAMPLE_COUNT_4_BIT,
                         32, 32, 0x60000000ull);
   struct hk_image *res_srgb =
      create_bound_image(dev, VK_FORMAT_R8G8B8A8_SRGB, VK_SAMPLE_COUNT_1_BIT,
                         32, 32, 0x62000000ull);
   res_info.srcImage = hk_image_to_handle(ms4_srgb);
   res_info.dstImage = hk_image_to_handle(res_srgb);
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(precomp_dispatches == 0);
   assert(vk_meta_resolve_calls == 0);

   /* VkResolveImageModeInfoKHR modes (AVERAGE/MIN/MAX/SAMPLE_ZERO), non-zero
    * flags, and sparse images on both compute-only and graphics devices. */
   for (unsigned gfx_dev = 0; gfx_dev < 2; ++gfx_dev) {
      const bool saved_compute_only =
         (dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_ONLY) != 0;
      if (gfx_dev)
         dev->dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_ONLY;
      else
         dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_ONLY;

      res_info.pNext = NULL;
      res_info.srcImage = hk_image_to_handle(ms4_abgr);
      res_info.dstImage = hk_image_to_handle(res_abgr);

      /* Default (no pNext): raw fast path with resolve_mode == 0 (AVERAGE). */
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(resolve_unorm8x4_dispatches == 1);
      assert(last_resolve_unorm8x4_args.resolve_mode == 0);
      assert(vk_meta_resolve_calls == 0);

      /* Explicit AVERAGE/MIN/MAX map to resolve_mode 0/1/2. */
      static const struct {
         VkResolveModeFlagBits mode;
         uint32_t expected_raw;
      } raw_modes[] = {
         {VK_RESOLVE_MODE_AVERAGE_BIT, 0u},
         {VK_RESOLVE_MODE_MIN_BIT, 1u},
         {VK_RESOLVE_MODE_MAX_BIT, 2u},
      };
      for (unsigned m = 0; m < ARRAY_SIZE(raw_modes); ++m) {
         VkResolveImageModeInfoKHR mode_info = {
            .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_MODE_INFO_KHR,
            .flags = 0,
            .resolveMode = raw_modes[m].mode,
         };
         res_info.pNext = &mode_info;
         reset_counters();
         init_cmd(cmd, pool, dev);
         hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(resolve_unorm8x4_dispatches == 1);
         assert(last_resolve_unorm8x4_args.resolve_mode ==
                raw_modes[m].expected_raw);
         assert(vk_meta_resolve_calls == 0);
      }

      /* SAMPLE_ZERO must bypass the raw fast path. */
      VkResolveImageModeInfoKHR sample_zero = {
         .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_MODE_INFO_KHR,
         .flags = 0,
         .resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      };
      res_info.pNext = &sample_zero;
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
      assert(resolve_unorm8x4_dispatches == 0);
      if (gfx_dev) {
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(vk_meta_resolve_calls == 1);
      } else {
         assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
         assert(vk_meta_resolve_calls == 0);
      }

      /* Non-zero flags must bypass the raw fast path even with AVERAGE. */
      VkResolveImageModeInfoKHR flagged = {
         .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_MODE_INFO_KHR,
         .flags = VK_RESOLVE_IMAGE_SKIP_TRANSFER_FUNCTION_BIT_KHR,
         .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
      };
      res_info.pNext = &flagged;
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
      assert(resolve_unorm8x4_dispatches == 0);
      if (gfx_dev) {
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(vk_meta_resolve_calls == 1);
      } else {
         assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
         assert(vk_meta_resolve_calls == 0);
      }

      /* Sparse src or dst image must bypass the raw global load/store path. */
      res_info.pNext = NULL;
      for (unsigned which = 0; which < 2; ++which) {
         struct hk_image *target = which == 0 ? ms4_abgr : res_abgr;
         target->vk.create_flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
         reset_counters();
         init_cmd(cmd, pool, dev);
         hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
         target->vk.create_flags &= ~VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
         assert(resolve_unorm8x4_dispatches == 0);
         if (gfx_dev) {
            assert(cmd->vk.record_result == VK_SUCCESS);
            assert(vk_meta_resolve_calls == 1);
         } else {
            assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
            assert(vk_meta_resolve_calls == 0);
         }
      }

      if (saved_compute_only)
         dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_ONLY;
      else
         dev->dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_ONLY;
   }
   res_info.pNext = NULL;

   hk_DestroyImage(device, hk_image_to_handle(ms2_bgra), NULL);
   hk_DestroyImage(device, hk_image_to_handle(res_bgra), NULL);
   hk_DestroyImage(device, hk_image_to_handle(ms4_abgr), NULL);
   hk_DestroyImage(device, hk_image_to_handle(res_abgr), NULL);
   hk_DestroyImage(device, hk_image_to_handle(ms4_srgb), NULL);
   hk_DestroyImage(device, hk_image_to_handle(res_srgb), NULL);

   /* Non-raw resolve (RGBA16F) always fails closed on compute-only. */
   struct hk_image *ms4_f16 =
      create_bound_image(dev, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_SAMPLE_COUNT_4_BIT, 32, 32, 0x54000000ull);
   struct hk_image *res_f16 =
      create_bound_image(dev, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_SAMPLE_COUNT_1_BIT, 32, 32, 0x56000000ull);
   res_info.srcImage = hk_image_to_handle(ms4_f16);
   res_info.dstImage = hk_image_to_handle(res_f16);
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(vk_meta_resolve_calls == 0);

   /* 4. Compressed-layout fallback refusal: even if a compressed multisampled
    * layout reaches copy/upload on a compute-only device, it must fail closed
    * instead of emitting a graphics render pass. */
   ms4_f16->planes[0].layout.compressed = true;
   VkImageCopy2 comp_region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .dstSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .extent = { 32, 32, 1 },
   };
   VkCopyImageInfo2 comp_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = hk_image_to_handle(ms4_f16),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = hk_image_to_handle(ms4_f16),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &comp_region,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &comp_copy);
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(vk_meta_copy_image_gfx_calls == 0);

   /* Compressed buffer upload into a multisampled image also fails closed. */
   b2i_info.dstImage = hk_image_to_handle(ms4_f16);
   b2i_region.imageExtent = (VkExtent3D){ 32, 32, 1 };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_info);
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(vk_meta_copy_buf2img_gfx_calls == 0);

   /* 5. Graphics-only blit fallback fails closed on compute-only. */
   VkImageBlit2 blit_region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
      .srcSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .srcOffsets = { { 0, 0, 0 }, { 32, 32, 1 } },
      .dstSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .dstOffsets = { { 0, 0, 0 }, { 16, 16, 1 } },
   };
   VkBlitImageInfo2 blit_info = {
      .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
      .srcImage = hk_image_to_handle(res_f16),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = hk_image_to_handle(res_f16),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &blit_region,
      .filter = VK_FILTER_LINEAR,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &blit_info);
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(vk_meta_blit_calls == 0);

   /* 6. Gen10 compressed buffer-to-image compute upload (both M5/AGX3C and
    * M6/AGX3D) and AGX3 compressed-source -> uncompressed-destination compute
    * copy (Gen9/AGX3B, M5/AGX3C, and M6/AGX3D). */
   pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
   dev->vk.dispatch_table.CmdPipelineBarrier2 = stub_cmd_pipeline_barrier2;

   const enum ail_layout_policy chip_policy =
      ail_layout_policy_for_descriptor_generation(
         agx_chip_descriptor_generation(chip));
   struct hk_image comp_img = {0};
   vk_object_base_init(&dev->vk, &comp_img.vk.base, VK_OBJECT_TYPE_IMAGE);
   comp_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   comp_img.vk.image_type = VK_IMAGE_TYPE_2D;
   comp_img.vk.extent = (VkExtent3D){ 64, 64, 1 };
   comp_img.vk.mip_levels = 1;
   comp_img.vk.array_layers = 1;
   comp_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   comp_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   comp_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   comp_img.vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                       VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   comp_img.plane_count = 1;
   comp_img.planes[0].layout = (struct ail_layout){
      .width_px = 64,
      .height_px = 64,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .renderable = true,
      .policy = chip_policy,
      .g18g = agx_chip_is_agx3d(chip),
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   ail_make_miptree(&comp_img.planes[0].layout);
   comp_img.planes[0].addr = 0x64000000ull;

   /* 6a. Unaligned partial compressed buffer upload takes the Gen10 storage
    * PBE compute path on both M5 (AGX3C) and M6 (AGX3D). */
   VkBufferImageCopy2 comp_b2i_region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .imageOffset = { 4, 4, 0 },
      .imageExtent = { 32, 32, 1 },
   };
   VkCopyBufferToImageInfo2 comp_b2i = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = hk_buffer_to_handle(&src_buf),
      .dstImage = hk_image_to_handle(&comp_img),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &comp_b2i_region,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &comp_b2i);
   assert(vk_meta_copy_buf2img_gfx_calls == 0);
   if (hk_agx3_compressed_buf2img_chip_supported(chip)) {
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(agx2_compute_dispatches == 1);
      assert(last_meta_key_equals("hk-agx3-compressed-buf2img-layout"));
   } else {
      assert(!last_meta_key_equals("hk-agx3-compressed-buf2img-layout"));
   }

   /* 6b. Compressed-source -> uncompressed-destination image copy takes the
    * batched compute copy across all AGX3 families (AGX3B, M5/AGX3C, M6/AGX3D),
    * including multi-layer 2D arrays under AIL_LAYOUT_POLICY_M5. */
   VkImageCopy2 c2u_region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .dstSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .extent = { 64, 64, 1 },
   };
   VkCopyImageInfo2 c2u_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = hk_image_to_handle(&comp_img),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = hk_image_to_handle(img_1x),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &c2u_region,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &c2u_copy);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(vk_meta_copy_image_gfx_calls == 0);
   if (hk_agx3_comp_src_copy_chip_supported(chip)) {
      assert(agx2_compute_dispatches == 1);
      assert(last_meta_key_equals("hk-g17p-comp-src-copy-layout"));
   } else {
      assert(!last_meta_key_equals("hk-g17p-comp-src-copy-layout"));
   }

   if (hk_agx3_comp_src_copy_chip_supported(chip)) {
      struct hk_image comp_arr = comp_img;
      comp_arr.vk.array_layers = 3;
      comp_arr.planes[0].layout = (struct ail_layout){
         .width_px = 64,
         .height_px = 64,
         .depth_px = 3,
         .levels = 1,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .renderable = true,
         .policy = chip_policy,
         .g18g = agx_chip_is_agx3d(chip),
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      ail_make_miptree(&comp_arr.planes[0].layout);
      comp_arr.planes[0].addr = 0x66000000ull;

      struct hk_image plain_arr = comp_arr;
      plain_arr.planes[0].layout = (struct ail_layout){
         .width_px = 64,
         .height_px = 64,
         .depth_px = 3,
         .levels = 1,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = false,
         .writeable_image = true,
         .renderable = true,
         .policy = chip_policy,
         .g18g = agx_chip_is_agx3d(chip),
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      ail_make_miptree(&plain_arr.planes[0].layout);
      plain_arr.planes[0].addr = 0x68000000ull;

      VkImageCopy2 arr_region = c2u_region;
      arr_region.srcSubresource.layerCount = 3;
      arr_region.dstSubresource.layerCount = 3;
      VkCopyImageInfo2 arr_copy = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&comp_arr),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&plain_arr),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &arr_region,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &arr_copy);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_copy_image_gfx_calls == 0);
      assert(agx2_compute_dispatches == 1);
      assert(last_dispatch_groups[2] == 3);
      assert(last_meta_key_equals("hk-g17p-comp-src-copy-layout"));
   }

   hk_DestroyImage(device, hk_image_to_handle(img_1x), NULL);
   hk_DestroyImage(device, hk_image_to_handle(ms4_unorm), NULL);
   hk_DestroyImage(device, hk_image_to_handle(res_unorm), NULL);
   hk_DestroyImage(device, hk_image_to_handle(ms4_f16), NULL);
   hk_DestroyImage(device, hk_image_to_handle(res_f16), NULL);
   vk_object_base_finish(&src_buf.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   hk_device_finish_meta(dev);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

static void
test_large_image_clears_and_host_copies(enum agx_chip chip,
                                        enum agx_barrier expected_clear_barrier,
                                        bool run_host_copies)
{
   const uint64_t gib4 = UINT64_C(4) * 1024 * 1024 * 1024;
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->dev.chip = chip;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.pool = &pool->vk;

   /* 1. Uncompressed 16384x16384x1 RGBA32F clear (4 GiB single level):
    * hk_clear_image() must preserve the 64-bit level size instead of
    * truncating 4 GiB to 0 in uint32_t. */
   struct hk_image clear_img = {0};
   clear_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   clear_img.vk.format = VK_FORMAT_R32G32B32A32_SFLOAT;
   clear_img.vk.image_type = VK_IMAGE_TYPE_2D;
   clear_img.vk.extent = (VkExtent3D){16384, 16384, 1};
   clear_img.vk.mip_levels = 1;
   clear_img.vk.array_layers = 1;
   clear_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   clear_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   clear_img.plane_count = 1;
   clear_img.planes[0].addr = UINT64_C(0x1000000000);
   clear_img.planes[0].layout = (struct ail_layout){
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&clear_img.planes[0].layout);
   assert(ail_get_level_size_B(&clear_img.planes[0].layout, 0) == gib4);

   const uint32_t clear_color[4] = {0x3f800000u, 0x40000000u, 0x40400000u,
                                    0x40800000u};
   VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };

   assert(expected_clear_barrier == AGX_BARRIER_OVERLAP);

   reset_counters();
   hk_clear_image(cmd, &clear_img, PIPE_FORMAT_NONE, clear_color, &range, true);
   assert(fill_dispatch_count == 1);
   assert(fill_dispatches[0].barrier == expected_clear_barrier);
   assert(fill_dispatches[0].grid.count[0] ==
          agx_fill_uint4_threads_x((uint32_t)(gib4 / 16)));
   assert(fill_dispatches[0].grid.count[1] == 1);
   assert(fill_dispatches[0].args.address == clear_img.planes[0].addr);
   assert(fill_dispatches[0].args.layer_stride_uint4 == (uint32_t)(gib4 / 16));
   assert(fill_dispatches[0].args.count_uint4 == (uint32_t)(gib4 / 16));

   /* 2. Uncompressed 16384x16384x20 RGBA32F array clear (80 GiB total):
    * exceeds libagx_fill_uint4's 32-bit uint4 index span (64 GiB), so
    * hk_clear_image() must split dispatches per layer with 64-bit addresses. */
   clear_img.vk.array_layers = 20;
   clear_img.planes[0].layout = (struct ail_layout){
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 20,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&clear_img.planes[0].layout);
   range.layerCount = 20;

   reset_counters();
   hk_clear_image(cmd, &clear_img, PIPE_FORMAT_NONE, clear_color, &range, true);
   assert(fill_dispatch_count == 20);
   for (unsigned l = 0; l < 20; ++l) {
      assert(fill_dispatches[l].barrier == expected_clear_barrier);
      assert(fill_dispatches[l].grid.count[0] ==
             agx_fill_uint4_threads_x((uint32_t)(gib4 / 16)));
      assert(fill_dispatches[l].grid.count[1] == 1);
      assert(fill_dispatches[l].args.address ==
             clear_img.planes[0].addr + (uint64_t)l * gib4);
      assert(fill_dispatches[l].args.layer_stride_uint4 == 0);
      assert(fill_dispatches[l].args.count_uint4 == (uint32_t)(gib4 / 16));
   }

   /* 2b. Synthetic single-layer clear with exactly 2^32 uint4s (64 GiB):
    * final element index is UINT32_MAX, so hk_stride_span_fits_u32() is true,
    * yet size_uint4 itself overflows uint32_t and would dispatch grid.x == 0
    * if passed to the unsplit path. Must split into UINT32_MAX + 1 chunks. */
   struct hk_image boundary_img = clear_img;
   boundary_img.vk.array_layers = 1;
   boundary_img.planes[0].layout = (struct ail_layout){
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&boundary_img.planes[0].layout);
   boundary_img.planes[0].layout.size_B = UINT64_C(1) << 36;
   boundary_img.planes[0].layout.layer_stride_B = UINT64_C(1) << 36;
   boundary_img.planes[0].layout.level_offsets_B[0] = 0;
   boundary_img.planes[0].layout.level_offsets_B[1] = UINT64_C(1) << 36;
   assert(ail_get_level_size_B(&boundary_img.planes[0].layout, 0) ==
          (UINT64_C(1) << 36));
   VkImageSubresourceRange boundary_range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   reset_counters();
   hk_clear_image(cmd, &boundary_img, PIPE_FORMAT_NONE, clear_color,
                  &boundary_range, true);
   assert(fill_dispatch_count == 2);
   assert(fill_dispatches[0].grid.count[0] ==
          agx_fill_uint4_threads_x(UINT32_MAX));
   assert(fill_dispatches[0].grid.count[0] == (UINT32_C(1) << 30));
   assert(fill_dispatches[0].grid.count[1] == 1);
   assert(fill_dispatches[0].args.address == boundary_img.planes[0].addr);
   assert(fill_dispatches[0].args.layer_stride_uint4 == 0);
   assert(fill_dispatches[0].args.count_uint4 == UINT32_MAX);
   assert(fill_dispatches[1].grid.count[0] == 1);
   assert(fill_dispatches[1].grid.count[1] == 1);
   assert(fill_dispatches[1].args.address ==
          boundary_img.planes[0].addr + (uint64_t)UINT32_MAX * 16);
   assert(fill_dispatches[1].args.layer_stride_uint4 == 0);
   assert(fill_dispatches[1].args.count_uint4 == 1);

   /* 3. Compressed 20-layer array clear past 64 GiB body span:
    * libagx_fast_clear indexes body in 32-bit uint4 units, so hk_clear_image()
    * must split per-layer with 64-bit body and metadata addresses. */
   clear_img.planes[0].layout = (struct ail_layout){
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 20,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&clear_img.planes[0].layout);
   assert(ail_is_level_logically_compressed(&clear_img.planes[0].layout, 0));

   reset_counters();
   hk_clear_image(cmd, &clear_img, PIPE_FORMAT_NONE, clear_color, &range, true);
   assert(fast_clear_dispatch_count == 20);
   for (unsigned l = 0; l < 20; ++l) {
      assert(fast_clear_dispatches[l].barrier == expected_clear_barrier);
      assert(fast_clear_dispatches[l].grid.count[2] == 1);
      assert(fast_clear_dispatches[l].args.body ==
             clear_img.planes[0].addr +
                (uint64_t)l * clear_img.planes[0].layout.layer_stride_B);
      assert(fast_clear_dispatches[l].args.meta ==
             clear_img.planes[0].addr +
                clear_img.planes[0].layout.metadata_offset_B +
                (uint64_t)l *
                   clear_img.planes[0].layout.compression_layer_stride_B);
      assert(fast_clear_dispatches[l].args.body_layer_stride_uint4 == 0);
      assert(fast_clear_dispatches[l].args.meta_layer_stride_tl == 0);
   }

   /* 3b. Single-layer compressed 4x MSAA 16384x16384 RGBA32F clear (16 GiB):
    * body size exceeds 4 GiB so libagx_fast_clear must widen twiddled *
    * blocksize_B to 64-bit before dividing by sizeof(uint4), while still
    * fitting in one batched dispatch (size_uint4 = 1 GiB <= UINT32_MAX). */
   struct hk_image msaa_comp_img = clear_img;
   msaa_comp_img.vk.array_layers = 1;
   msaa_comp_img.vk.samples = VK_SAMPLE_COUNT_4_BIT;
   msaa_comp_img.planes[0].layout = (struct ail_layout){
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 4,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&msaa_comp_img.planes[0].layout);
   assert(ail_is_level_logically_compressed(&msaa_comp_img.planes[0].layout, 0));
   assert(ail_get_level_size_B(&msaa_comp_img.planes[0].layout, 0) == 4 * gib4);
   reset_counters();
   hk_clear_image(cmd, &msaa_comp_img, PIPE_FORMAT_NONE, clear_color,
                  &boundary_range, true);
   assert(fast_clear_dispatch_count == 1);
   assert(fast_clear_dispatches[0].barrier == expected_clear_barrier);
   assert(fast_clear_dispatches[0].grid.count[0] ==
          ail_metadata_width_tl(&msaa_comp_img.planes[0].layout, 0));
   assert(fast_clear_dispatches[0].grid.count[1] ==
          ail_metadata_height_tl(&msaa_comp_img.planes[0].layout, 0));
   assert(fast_clear_dispatches[0].grid.count[2] == 1);
   assert(fast_clear_dispatches[0].args.body == msaa_comp_img.planes[0].addr);
   assert(fast_clear_dispatches[0].args.meta ==
          msaa_comp_img.planes[0].addr +
             msaa_comp_img.planes[0].layout.metadata_offset_B);
   assert(fast_clear_dispatches[0].args.body_layer_stride_uint4 ==
          (uint32_t)(msaa_comp_img.planes[0].layout.layer_stride_B / 16));

   /* 4. Host image copies across 4 GiB layer strides using sparse anonymous
    * mappings (only the few touched pages fault in). A 32-bit process cannot
    * map 8 GiB, so those builds stop here.
    */
   if (!run_host_copies || sizeof(void *) < 8)
      goto done;

   const size_t map_size = (size_t)(2 * gib4);
   uint8_t *host_buf = mmap(NULL, map_size, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
   uint8_t *img_a_buf = mmap(NULL, map_size, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
   uint8_t *img_b_buf = mmap(NULL, map_size, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
   assert(host_buf != MAP_FAILED && img_a_buf != MAP_FAILED &&
          img_b_buf != MAP_FAILED);

   struct hk_device_memory mem_a = {.copy_map = img_a_buf};
   struct hk_device_memory mem_b = {.copy_map = img_b_buf};
   struct hk_image img_a = {0};
   struct hk_image img_b = {0};
   const VkDevice vk_dev = hk_device_to_handle(dev);

   const uint32_t pix0[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
   const uint32_t pix1[4] = {0xaaaaaaaau, 0xbbbbbbbbu, 0xccccccccu, 0xddddddddu};
   const uint32_t zero_pix[4] = {0, 0, 0, 0};

   /* 4a. Linear 2-layer 16384x16384 RGBA32F (layer_stride_B == 4 GiB) with
    * memoryRowLength = 16384, memoryImageHeight = 16384 (host layer stride ==
    * 4 GiB) and imageOffset.y = 16383 (row offset near 4 GiB). */
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool tiled = (pass == 1);
      memset(&img_a, 0, sizeof(img_a));
      img_a.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_a.vk.format = VK_FORMAT_R32G32B32A32_SFLOAT;
      img_a.vk.image_type = VK_IMAGE_TYPE_2D;
      img_a.vk.extent = (VkExtent3D){16384, 16384, 1};
      img_a.vk.mip_levels = 1;
      img_a.vk.array_layers = 2;
      img_a.vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img_a.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      img_a.plane_count = 1;
      img_a.planes[0].mem = &mem_a;
      img_a.planes[0].layout = (struct ail_layout){
         .width_px = 16384,
         .height_px = 16384,
         .depth_px = 2,
         .levels = 1,
         .sample_count_sa = 1,
         .tiling = tiled ? AIL_TILING_GPU : AIL_TILING_LINEAR,
         .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      };
      ail_make_miptree(&img_a.planes[0].layout);
      assert(img_a.planes[0].layout.layer_stride_B == gib4);

      img_b = img_a;
      img_b.planes[0].mem = &mem_b;

      const uint32_t off_x = tiled ? 3 : 5;
      const uint32_t off_y = tiled ? 7 : 16383;
      const uint64_t elem_off_0 =
         tiled ? ail_get_tiled_element_B(&img_a.planes[0].layout, 0, off_x,
                                         off_y, 0)
               : ail_get_linear_pixel_B(&img_a.planes[0].layout, 0, off_x,
                                        off_y, 0);
      const uint64_t elem_off_1 =
         tiled ? ail_get_tiled_element_B(&img_a.planes[0].layout, 0, off_x,
                                         off_y, 1)
               : ail_get_linear_pixel_B(&img_a.planes[0].layout, 0, off_x,
                                        off_y, 1);
      assert(elem_off_1 == elem_off_0 + gib4);

      memcpy(host_buf, pix0, sizeof(pix0));
      memcpy(host_buf + gib4, pix1, sizeof(pix1));
      memcpy(img_a_buf + elem_off_0, zero_pix, sizeof(zero_pix));
      memcpy(img_a_buf + elem_off_1, zero_pix, sizeof(zero_pix));
      memcpy(img_b_buf + elem_off_0, zero_pix, sizeof(zero_pix));
      memcpy(img_b_buf + elem_off_1, zero_pix, sizeof(zero_pix));

      VkMemoryToImageCopyEXT m2i_region = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT,
         .pHostPointer = host_buf,
         .memoryRowLength = 16384,
         .memoryImageHeight = 16384,
         .imageSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 2,
         },
         .imageOffset = {(int32_t)off_x, (int32_t)off_y, 0},
         .imageExtent = {1, 1, 1},
      };
      VkCopyMemoryToImageInfoEXT m2i_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT,
         .dstImage = hk_image_to_handle(&img_a),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &m2i_region,
      };
      assert(hk_CopyMemoryToImageEXT(vk_dev, &m2i_info) == VK_SUCCESS);
      assert(memcmp(img_a_buf + elem_off_0, pix0, sizeof(pix0)) == 0);
      assert(memcmp(img_a_buf + elem_off_1, pix1, sizeof(pix1)) == 0);

      VkImageCopy2 i2i_region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = m2i_region.imageSubresource,
         .srcOffset = m2i_region.imageOffset,
         .dstSubresource = m2i_region.imageSubresource,
         .dstOffset = m2i_region.imageOffset,
         .extent = {1, 1, 1},
      };
      VkCopyImageToImageInfoEXT i2i_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_IMAGE_INFO_EXT,
         .srcImage = hk_image_to_handle(&img_a),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstImage = hk_image_to_handle(&img_b),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &i2i_region,
      };
      assert(hk_CopyImageToImageEXT(vk_dev, &i2i_info) == VK_SUCCESS);
      assert(memcmp(img_b_buf + elem_off_0, pix0, sizeof(pix0)) == 0);
      assert(memcmp(img_b_buf + elem_off_1, pix1, sizeof(pix1)) == 0);

      memcpy(host_buf, zero_pix, sizeof(zero_pix));
      memcpy(host_buf + gib4, zero_pix, sizeof(zero_pix));
      VkImageToMemoryCopyEXT i2m_region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY_EXT,
         .pHostPointer = host_buf,
         .memoryRowLength = 16384,
         .memoryImageHeight = 16384,
         .imageSubresource = m2i_region.imageSubresource,
         .imageOffset = m2i_region.imageOffset,
         .imageExtent = {1, 1, 1},
      };
      VkCopyImageToMemoryInfoEXT i2m_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO_EXT,
         .srcImage = hk_image_to_handle(&img_b),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &i2m_region,
      };
      assert(hk_CopyImageToMemoryEXT(vk_dev, &i2m_info) == VK_SUCCESS);
      assert(memcmp(host_buf, pix0, sizeof(pix0)) == 0);
      assert(memcmp(host_buf + gib4, pix1, sizeof(pix1)) == 0);
   }

   /* 4b. Full-row-span > 4 GiB tiled 32bpp host copy:
    * 16384x16384 R8G8B8A8 with memoryRowLength = 1048576 (4 MiB pitch) and
    * extent = {64, 1025, 1} crosses the 4 GiB row-offset boundary at y = 1024.
    * Exercises both full-tile ail_tile_32bpp/ail_detile_32bpp and partial-tile
    * memcpy_small paths without 32-bit (y0 - sy) * linear_pitch_B wraparound. */
   {
      struct hk_image r8_img = {0};
      r8_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      r8_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      r8_img.vk.image_type = VK_IMAGE_TYPE_2D;
      r8_img.vk.extent = (VkExtent3D){16384, 16384, 1};
      r8_img.vk.mip_levels = 1;
      r8_img.vk.array_layers = 1;
      r8_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
      r8_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      r8_img.plane_count = 1;
      r8_img.planes[0].layout = (struct ail_layout){
         .width_px = 16384,
         .height_px = 16384,
         .depth_px = 1,
         .levels = 1,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      ail_make_miptree(&r8_img.planes[0].layout);
      assert(r8_img.planes[0].layout.size_B <= map_size);
      r8_img.planes[0].mem = &mem_a;

      const uint32_t row_len_px = 1048576u; /* 4 MiB linear_pitch_B */
      const uint64_t pitch_B = (uint64_t)row_len_px * 4;
      const uint32_t px_row0 = 0x11223344u;
      const uint32_t px_row1024 = 0xaabbccddu;
      const uint32_t px_zero = 0u;
      memcpy(host_buf, &px_row0, sizeof(px_row0));
      memcpy(host_buf + pitch_B * 1024, &px_row1024, sizeof(px_row1024));

      VkMemoryToImageCopyEXT span_m2i = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT,
         .pHostPointer = host_buf,
         .memoryRowLength = row_len_px,
         .memoryImageHeight = 1025,
         .imageSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
         .imageOffset = {0, 0, 0},
         .imageExtent = {64, 1025, 1},
      };
      VkCopyMemoryToImageInfoEXT span_m2i_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT,
         .dstImage = hk_image_to_handle(&r8_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &span_m2i,
      };
      assert(hk_CopyMemoryToImageEXT(vk_dev, &span_m2i_info) == VK_SUCCESS);

      memcpy(host_buf, &px_zero, sizeof(px_zero));
      memcpy(host_buf + pitch_B * 1024, &px_zero, sizeof(px_zero));

      VkImageToMemoryCopyEXT span_i2m = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY_EXT,
         .pHostPointer = host_buf,
         .memoryRowLength = row_len_px,
         .memoryImageHeight = 1025,
         .imageSubresource = span_m2i.imageSubresource,
         .imageOffset = {0, 0, 0},
         .imageExtent = {64, 1025, 1},
      };
      VkCopyImageToMemoryInfoEXT span_i2m_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO_EXT,
         .srcImage = hk_image_to_handle(&r8_img),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &span_i2m,
      };
      assert(hk_CopyImageToMemoryEXT(vk_dev, &span_i2m_info) == VK_SUCCESS);

      uint32_t got0 = 0, got1024 = 0;
      memcpy(&got0, host_buf, sizeof(got0));
      memcpy(&got1024, host_buf + pitch_B * 1024, sizeof(got1024));
      assert(got0 == px_row0);
      assert(got1024 == px_row1024);
   }

   munmap(host_buf, map_size);
   munmap(img_a_buf, map_size);
   munmap(img_b_buf, map_size);
done:
   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

static void
test_zero_init_compressed_transition(enum agx_chip chip)
{
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = chip;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.framebufferColorSampleCounts = 1 | 2 | 4;
   pdev->vk.properties.framebufferDepthSampleCounts = 1 | 2 | 4;
   pdev->vk.properties.framebufferStencilSampleCounts = 1 | 2 | 4;

   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   VkDevice device = hk_device_to_handle(dev);

   /* 256x256 mipmapped RGBA8 image in ZERO_INITIALIZED_EXT: levels 0..4
    * (256..16) are compressed, levels 5..8 (8..1) are uncompressed. */
   VkImageCreateInfo color_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 256, 256, 1 },
      .mipLevels = 9,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT,
   };
   VkImage color_handle = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &color_info, NULL, &color_handle) ==
          VK_SUCCESS);
   struct hk_image *color = hk_image_from_handle(color_handle);
   assert(color->planes[0].layout.compressed);
   color->planes[0].addr = 0x40000000ull;

   unsigned compressed_levels = 0;
   for (uint32_t l = 0; l < 9; ++l) {
      if (ail_is_level_logically_compressed(&color->planes[0].layout, l))
         compressed_levels++;
   }
   assert(compressed_levels == 5);

   VkImageMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = color_handle,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0,
         .levelCount = VK_REMAINING_MIP_LEVELS,
         .baseArrayLayer = 0,
         .layerCount = VK_REMAINING_ARRAY_LAYERS,
      },
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar,
   };

   init_cmd(cmd, pool, dev);
   reset_counters();
   uint16_t dst_kinds = 0;
   const bool needs_init = brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds);
   if (agx_chip_g17_m5(chip)) {
      /* M5 decodes zeroed compression metadata as zero directly. */
      assert(!needs_init);
   } else {
      /* AGX2 and Gen9 initialize only the compressed levels to solid zero. */
      assert(needs_init);
      assert(dst_kinds != 0);
      brl_discard_init_record(cmd, &dep, dst_kinds);
      assert(fast_clear_dispatch_count == compressed_levels);
      assert(fill_dispatch_count == 0);
      const uint32_t expected_mode =
         (uint32_t)ail_tile_mode_solid(PIPE_FORMAT_R8G8B8A8_UNORM);
      for (unsigned l = 0; l < compressed_levels; ++l) {
         assert(fast_clear_dispatches[l].args.a == 0);
         assert(fast_clear_dispatches[l].args.b == 0);
         assert(fast_clear_dispatches[l].args.c == 0);
         assert(fast_clear_dispatches[l].args.d == 0);
         assert(fast_clear_dispatches[l].args.solid_mode == expected_mode);
         assert(fast_clear_dispatches[l].grid.count[0] ==
                ail_metadata_width_tl(&color->planes[0].layout, l));
         assert(fast_clear_dispatches[l].grid.count[1] ==
                ail_metadata_height_tl(&color->planes[0].layout, l));
      }

      /* The image read as zero before the transition, so every later
       * command waits for the initialization, as if the barrier had named
       * ALL_COMMANDS: the CTS samples the image in a fragment shader after
       * a barrier whose only destination stage is the compute shader
       * (memory.zero_initialize_device_memory.image_transition.
       * *_sampled_shader_frag_*). */
      VkImageMemoryBarrier2 all = bar;
      all.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      uint16_t all_src = 0, all_dst = 0;
      brl_sync_image_barrier_kinds(&all, hk_sync_image_class(cmd), &all_src,
                                   &all_dst);
      /* With what later barriers can chain from. HK_SYNC_COMPUTE stands for
       * HK_SYNC_CHAIN_COMPUTE. */
      assert(all_dst & HK_SYNC_COMPUTE);
      all_dst |= HK_SYNC_CHAIN_INPUT | HK_SYNC_CHAIN_GEOM;
      bar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      assert(brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));
      assert(dst_kinds == all_dst);
      assert(dst_kinds & (HK_SYNC_GFX | HK_SYNC_GFX_FRAG));
      assert(dst_kinds & HK_SYNC_XFER);
      brl_discard_init_record(cmd, &dep, dst_kinds);
      bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;

      /* Transitions covering only uncompressed tail mips skip init. */
      bar.subresourceRange.baseMipLevel = 5;
      bar.subresourceRange.levelCount = 4;
      assert(!brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));

      /* Discarding to UNDEFINED or staying in ZERO_INITIALIZED_EXT skips init. */
      bar.subresourceRange.baseMipLevel = 0;
      bar.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
      bar.newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      assert(!brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));
      bar.newLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT;
      assert(!brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));
   }
   hk_DestroyImage(device, color_handle, NULL);

   /* Combined D32_SFLOAT_S8_UINT: per-aspect and combined transitions init
    * only the targeted compressed planes. */
   if (!agx_chip_g17_m5(chip)) {
      VkImageCreateInfo ds_info = color_info;
      ds_info.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
      ds_info.extent = (VkExtent3D){ 64, 64, 1 };
      ds_info.mipLevels = 1;
      ds_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      VkImage ds_handle = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ds_info, NULL, &ds_handle) == VK_SUCCESS);
      struct hk_image *ds = hk_image_from_handle(ds_handle);
      assert(ds->plane_count == 2);
      assert(ds->planes[0].layout.compressed);
      ds->planes[0].addr = 0x50000000ull;
      ds->planes[1].addr = 0x51000000ull;

      bar.image = ds_handle;
      bar.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
      bar.subresourceRange.baseMipLevel = 0;
      bar.subresourceRange.levelCount = 1;

      /* Depth-only barrier touches plane 0 only. */
      bar.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
      reset_counters();
      assert(brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));
      brl_discard_init_record(cmd, &dep, dst_kinds);
      assert(fast_clear_dispatch_count == 1);
      assert(fill_dispatch_count == 0);
      assert(fast_clear_dispatches[0].args.solid_mode ==
             (uint32_t)ail_tile_mode_solid(PIPE_FORMAT_R32_FLOAT));

      /* Combined depth+stencil barrier touches every compressed plane. */
      bar.subresourceRange.aspectMask =
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      const unsigned expected_planes =
         (ds->planes[0].layout.compressed ? 1u : 0u) +
         (ds->planes[1].layout.compressed ? 1u : 0u);
      reset_counters();
      assert(brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));
      brl_discard_init_record(cmd, &dep, dst_kinds);
      assert(fast_clear_dispatch_count == expected_planes);
      assert(fill_dispatch_count == 0);

      hk_DestroyImage(device, ds_handle, NULL);
   }

   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

static void
test_copy_image_3d_dispatch(enum agx_chip chip)
{
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = chip;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
   pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
   pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
   pdev->vk.properties.framebufferColorSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   pdev->vk.properties.framebufferDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   pdev->vk.properties.framebufferStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT;

   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   assert(hk_device_init_meta(dev) == VK_SUCCESS);
   VkDevice device = hk_device_to_handle(dev);

   /* 1. Multi-slice BC7 (16 B/block) 2D-array B2I collapses to one 3D dispatch
    *    with exact 64-bit slice strides and aligned width variant > 0. */
   VkImageCreateInfo bc_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_BC7_UNORM_BLOCK,
      .extent = { 64, 64, 1 },
      .mipLevels = 1,
      .arrayLayers = 8,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage bc_handle = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &bc_ci, NULL, &bc_handle) == VK_SUCCESS);
   struct hk_image *bc_img = hk_image_from_handle(bc_handle);
   bc_img->planes[0].addr = 0x20000000ull;

   struct hk_buffer buf = {0};
   vk_object_base_init(&dev->vk, &buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   buf.vk.size = 64 * 64 * 8;
   buf.vk.device_address = 0x10000000ull;

   VkBufferImageCopy2 reg = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .bufferOffset = 0,
      .imageSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 8,
      },
      .imageExtent = { 64, 64, 1 },
   };
   VkCopyBufferToImageInfo2 b2i = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = hk_buffer_to_handle(&buf),
      .dstImage = bc_handle,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &reg,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(copy_image_dispatches == 1);
   assert(last_copy_image_grid.count[2] == 8);
   assert(last_copy_image_args.slice_count == 8);
   assert(last_copy_image_args.dest_slice_stride_B ==
          bc_img->planes[0].layout.layer_stride_B);
   assert(last_copy_image_args.src_slice_stride_B == 16 * 16 * 16);
   assert(last_copy_image_idx != LIBAGX_COPY_IMAGE_0);

   /* 2. slice_count > maxComputeWorkGroupCount[2] falls back to per-slice
    *    dispatches cleanly. */
   pdev->vk.properties.maxComputeWorkGroupCount[2] = 4;
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(copy_image_dispatches == 8);
   assert(last_copy_image_grid.count[2] == 1);
   pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;

   /* 3. Multi-slice sub-region raw 3D image-to-image copy collapses to one 3D
    *    dispatch with exact first-slice offsets and layer strides (sub-rect
    *    disables linear_slice_B). */
   VkImageCreateInfo img3d_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_3D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64, 64, 8 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage src3d_h = VK_NULL_HANDLE, dst3d_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &img3d_ci, NULL, &src3d_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &img3d_ci, NULL, &dst3d_h) == VK_SUCCESS);
   struct hk_image *src3d = hk_image_from_handle(src3d_h);
   struct hk_image *dst3d = hk_image_from_handle(dst3d_h);
   src3d->planes[0].addr = 0x30000000ull;
   dst3d->planes[0].addr = 0x40000000ull;

   VkImageCopy2 ic = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .srcOffset = { 4, 4, 1 },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .dstOffset = { 8, 8, 2 },
      .extent = { 32, 32, 5 },
   };
   VkCopyImageInfo2 ci2 = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = src3d_h,
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = dst3d_h,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &ic,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &ci2);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(copy_image_dispatches == 1);
   assert(last_copy_image_grid.count[2] == 5);
   assert(last_copy_image_args.slice_count == 5);
   assert(last_copy_image_args.src_slice_stride_B ==
          src3d->planes[0].layout.layer_stride_B);
   assert(last_copy_image_args.dest_slice_stride_B ==
          dst3d->planes[0].layout.layer_stride_B);
   assert(last_copy_image_args.src ==
          src3d->planes[0].addr + ail_get_layer_level_B(&src3d->planes[0].layout, 1, 0));
   assert(last_copy_image_args.dest ==
          dst3d->planes[0].addr + ail_get_layer_level_B(&dst3d->planes[0].layout, 2, 0));

   /* 4. Misaligned slice stride (e.g. non-multiple-of-16 base or stride) forces
    *    width variant 0 when slice_count > 1. */
   VkImageCreateInfo bc_lin_ci = bc_ci;
   bc_lin_ci.arrayLayers = 4;
   bc_lin_ci.extent = (VkExtent3D){ 16, 16, 1 };
   VkImage bc2_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &bc_lin_ci, NULL, &bc2_h) == VK_SUCCESS);
   struct hk_image *bc2 = hk_image_from_handle(bc2_h);
   bc2->planes[0].addr = 0x50000000ull;
   /* Make destination layer_stride_B misaligned to 16B to verify slice-stride
    * alignment downgrade in hk_dispatch_raw_image_copy(). */
   bc2->planes[0].layout.layer_stride_B += 8;
   reg.imageSubresource.layerCount = 4;
   reg.imageExtent = (VkExtent3D){ 16, 16, 1 };
   b2i.dstImage = bc2_h;
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(copy_image_dispatches == 1);
   assert(last_copy_image_idx == LIBAGX_COPY_IMAGE_0);

   hk_DestroyImage(device, bc2_h, NULL);
   hk_DestroyImage(device, dst3d_h, NULL);
   hk_DestroyImage(device, src3d_h, NULL);
   hk_DestroyImage(device, bc_handle, NULL);
   free(cmd->tiled_upload_regions);
   free(cmd->tiled_upload_attach);
   vk_object_base_finish(&buf.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   hk_device_finish_meta(dev);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

static void
test_g15_legacy_msaa_color_to_stencil_copy(bool full_zls)
{
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = AGX_CHIP_G15S;
   pdev->dev.params.features =
      full_zls ? DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH : 0;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.framebufferColorSampleCounts = 1 | 2 | 4;
   pdev->vk.properties.framebufferDepthSampleCounts = 1 | 2 | 4;
   pdev->vk.properties.framebufferStencilSampleCounts = 1 | 2 | 4;

   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   VkDevice device = hk_device_to_handle(dev);

   VkImageCreateInfo src_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8_UINT,
      .extent = { 64, 64, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_4_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImageCreateInfo dst_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
      .extent = { 64, 64, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_4_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage src_handle = VK_NULL_HANDLE, dst_handle = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &src_info, NULL, &src_handle) == VK_SUCCESS);
   assert(hk_CreateImage(device, &dst_info, NULL, &dst_handle) == VK_SUCCESS);
   struct hk_image *src = hk_image_from_handle(src_handle);
   struct hk_image *dst = hk_image_from_handle(dst_handle);
   assert(src->planes[0].layout.compressed);
   assert(dst->planes[0].layout.compressed == full_zls);
   assert(!dst->planes[1].layout.compressed);
   src->planes[0].addr = 0x20000000ull;
   dst->planes[0].addr = 0x30000000ull;
   dst->planes[1].addr = 0x31000000ull;

   VkImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .layerCount = 1,
      },
      .dstSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT,
         .layerCount = 1,
      },
      .extent = { 64, 64, 1 },
   };
   VkCopyImageInfo2 copy_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = src_handle,
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = dst_handle,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &region,
   };

   memset(&last_copy_image_dst_props, 0, sizeof(last_copy_image_dst_props));
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &copy_info);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(vk_meta_copy_image_gfx_calls == 1);
   assert(last_copy_image_dst_props.depth_stencil_aspect_views);
   assert(last_copy_image_dst_props.stencil.view_format == VK_FORMAT_R8_UINT);
   assert(last_copy_image_dst_props.stencil.component_mask == BITFIELD_BIT(0));

   hk_DestroyImage(device, dst_handle, NULL);
   hk_DestroyImage(device, src_handle, NULL);
   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

struct test_tiled_upload_key {
   uint32_t object;
   uint32_t block_B;
   uint32_t elements_per_thread;
};

struct test_tiled_upload_push {
   uint64_t src, dst;
   uint32_t src_pitch_B;
   uint32_t x0, y0, width, height;
   uint32_t tiles_per_row;
   uint32_t tile_x0, tile_y0;
   uint32_t tile_w_log2, tile_h_log2;
};

static uint32_t
test_compact_even16(uint32_t v)
{
   v &= 0x5555u;
   v = (v | (v >> 1)) & 0x3333u;
   v = (v | (v >> 2)) & 0x0f0fu;
   return (v | (v >> 4)) & 0x00ffu;
}

static uint32_t
test_space_bits(uint32_t x)
{
   x &= 0x3fffu;
   x = (x | (x << 8)) & 0x00ff00ffu;
   x = (x | (x << 4)) & 0x0f0f0f0fu;
   x = (x | (x << 2)) & 0x33333333u;
   x = (x | (x << 1)) & 0x55555555u;
   return x;
}

static void
verify_tiled_upload_bit_exact(const struct test_tiled_upload_key *key,
                              const uint32_t groups[3],
                              const struct test_tiled_upload_push *push,
                              const struct ail_layout *layout, uint32_t level,
                              uint64_t expected_src, uint64_t expected_dst)
{
   assert(push->src == expected_src);
   assert(push->dst == expected_dst);

   const uint32_t twl = push->tile_w_log2;
   const uint32_t thl = push->tile_h_log2;
   const uint32_t tw = 1u << twl;
   const uint32_t th = 1u << thl;
   const uint32_t area_log2 = twl + thl;
   const size_t level_B =
      (size_t)(layout->level_offsets_B[level + 1] - layout->level_offsets_B[level]);
   const size_t src_B =
      (size_t)(push->height - 1) * push->src_pitch_B +
      (size_t)push->width * key->block_B;

   uint8_t *src = malloc(src_B);
   uint8_t *dst_tiled = malloc(level_B);
   uint8_t *dst_ref = malloc(level_B);
   assert(src && dst_tiled && dst_ref);

   for (size_t i = 0; i < src_B; ++i)
      src[i] = (uint8_t)((i * 131u + 17u) ^ (i >> 7));
   memset(dst_tiled, 0xa5, level_B);
   memset(dst_ref, 0xa5, level_B);

   /* Simulate hk_g17p_build_tiled_upload() exactly. */
   for (uint32_t wgz = 0; wgz < groups[2]; ++wgz) {
      for (uint32_t wgy = 0; wgy < groups[1]; ++wgy) {
         const uint32_t tile_x = push->tile_x0 + wgy;
         const uint32_t tile_y = push->tile_y0 + wgz;
         const uint32_t tile_el =
            (tile_y * push->tiles_per_row + tile_x) << area_log2;
         const uint32_t origin_x = tile_x << twl;
         const uint32_t origin_y = tile_y << thl;

         for (uint32_t wgx = 0; wgx < groups[0]; ++wgx) {
            for (uint32_t lid = 0; lid < 64; ++lid) {
               const uint32_t lane_x = test_compact_even16(lid);
               const uint32_t lane_y = test_compact_even16(lid >> 1);
               for (uint32_t j = 0; j < key->elements_per_thread; ++j) {
                  const uint32_t run = wgx * key->elements_per_thread + j;
                  const uint32_t m = (run << 6) | lid;
                  const uint32_t x =
                     origin_x | (test_compact_even16(run) << 3) | lane_x;
                  const uint32_t y =
                     origin_y | (test_compact_even16(run >> 1) << 3) | lane_y;
                  const uint32_t rx = x - push->x0;
                  const uint32_t ry = y - push->y0;
                  if (m < (1u << area_log2) &&
                      rx < push->width && ry < push->height) {
                     const uint32_t src_off =
                        ry * push->src_pitch_B + rx * key->block_B;
                     const uint32_t dst_off = (tile_el + m) * key->block_B;
                     assert((size_t)src_off + key->block_B <= src_B);
                     assert((size_t)dst_off + key->block_B <= level_B);
                     memcpy(dst_tiled + dst_off, src + src_off, key->block_B);
                  }
               }
            }
         }
      }
   }

   /* Reference: AIL Morton copy (libagx_copy_image_offset_pow2). */
   for (uint32_t ry = 0; ry < push->height; ++ry) {
      for (uint32_t rx = 0; rx < push->width; ++rx) {
         const uint32_t x = push->x0 + rx;
         const uint32_t y = push->y0 + ry;
         const uint32_t tile_idx =
            (y >> thl) * push->tiles_per_row + (x >> twl);
         const uint32_t morton =
            test_space_bits(x & (tw - 1)) | (test_space_bits(y & (th - 1)) << 1);
         const uint32_t dst_off =
            ((tile_idx << area_log2) + morton) * key->block_B;
         const uint32_t src_off = ry * push->src_pitch_B + rx * key->block_B;
         assert((size_t)dst_off + key->block_B <= level_B);
         memcpy(dst_ref + dst_off, src + src_off, key->block_B);
      }
   }

   assert(memcmp(dst_tiled, dst_ref, level_B) == 0);
   free(dst_ref);
   free(dst_tiled);
   free(src);
}

/* A barrier can itself dispatch a shader that rewrites compressed storage.
 * The transfer in its first scope must already have read the staging bytes. */
static void
test_tiled_upload_before_decompress(struct hk_cmd_buffer *cmd,
                                    struct hk_cmd_pool *pool,
                                    struct hk_device *dev, struct hk_buffer *buf)
{
   VkDevice device = hk_device_to_handle(dev);
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_BC7_SRGB_BLOCK,
      .extent = {256, 256, 1},
      .mipLevels = 9,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage texture, storage;
   assert(hk_CreateImage(device, &ci, NULL, &texture) == VK_SUCCESS);
   struct agx_bo bo = {0};
   struct hk_device_memory mem = {.bo = &bo};
   struct hk_image *tex = hk_image_from_handle(texture);
   tex->planes[0].addr = 0x20000000;
   tex->planes[0].mem = &mem;
   buf->storage_backing_handle = 1;

   ci.format = VK_FORMAT_R8G8B8A8_UNORM;
   ci.mipLevels = 1;
   ci.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
   assert(hk_CreateImage(device, &ci, NULL, &storage) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(storage);
   assert(img->g17p_storage_decomp);
   struct hk_device_memory mixed = {.has_buffer_binding = 1};
   img->planes[0].mem = &mixed;
   img->planes[0].addr = buf->vk.device_address;
   hk_g17p_storage_note_storage_view(dev, img);
   struct agx_va va = {.addr = 0x50000000};
   struct agx_bo samplers = {.va = &va};
   dev->samplers.table.bo = &samplers;

   const VkBufferImageCopy2 regions[] = {
      {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {256, 256, 1},
      },
      {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .bufferOffset = 65536,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 4, 0, 1},
         .imageExtent = {16, 16, 1},
      },
   };
   const VkCopyBufferToImageInfo2 copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = hk_buffer_to_handle(buf),
      .dstImage = texture,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = ARRAY_SIZE(regions),
      .pRegions = regions,
   };
   const VkImageMemoryBarrier2 image = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .image = storage,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
   };
   const VkBufferMemoryBarrier2 buffer = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = memory.srcStageMask,
      .srcAccessMask = memory.srcAccessMask,
      .dstStageMask = memory.dstStageMask,
      .dstAccessMask = memory.dstAccessMask,
      .buffer = copy.srcBuffer,
      .size = VK_WHOLE_SIZE,
   };
   const VkDependencyInfo deps[] = {
      {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &image,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &memory,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &buffer,
      },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(deps); ++i) {
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_g17p_storage_cmd_init(&cmd->g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(cmd, img, 0, 1, 0, 1);
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      hk_CmdCopyBufferToImage2(cb, &copy);
      assert(cmd->tiled_upload_pending.count == 2);
      assert(cmd->tiled_upload_pending.single_address_ok);
      assert(agx2_compute_dispatches == 0);
      hk_CmdPipelineBarrier2(cb, &deps[i]);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(precomp_dispatches == 1);
      assert(cmd->g17p_storage.decompresses.size);
      assert(agx2_compute_dispatches == 1);
      assert(!cmd->tiled_upload_pending.count);
      hk_g17p_storage_cmd_fini(&cmd->g17p_storage);
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      vk_object_base_finish(&cmd->vk.base);
   }
   cmd->tiled_upload_regions = NULL;
   cmd->tiled_upload_attach = NULL;
   dev->samplers.table.bo = NULL;
   buf->storage_backing_handle = 0;
   hk_DestroyImage(device, storage, NULL);
   hk_DestroyImage(device, texture, NULL);
}

/* Queued buffer copies must also drain before a transfer-only barrier that
 * dispatches an aliased storage decompression. */
static void
test_copy_pending_before_buf_alias_decompress(struct hk_cmd_buffer *cmd,
                                              struct hk_cmd_pool *pool,
                                              struct hk_device *dev,
                                              struct hk_buffer *buf)
{
   VkDevice device = hk_device_to_handle(dev);
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {256, 256, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
   };
   VkImage storage;
   assert(hk_CreateImage(device, &ci, NULL, &storage) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(storage);
   assert(img->g17p_storage_decomp);
   struct hk_device_memory mixed = {.has_buffer_binding = 1};
   img->planes[0].mem = &mixed;
   img->planes[0].addr = buf->vk.device_address;
   hk_g17p_storage_note_storage_view(dev, img);
   struct agx_va va = {.addr = 0x50000000};
   struct agx_bo samplers = {.va = &va};
   dev->samplers.table.bo = &samplers;

   struct hk_buffer dst_buf = {0};
   vk_object_base_init(&dev->vk, &dst_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   dst_buf.vk.size = 4096;
   dst_buf.vk.device_address = 0x30000000ull;
   buf->storage_backing_handle = 1;
   dst_buf.storage_backing_handle = 1;

   const VkBufferCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
      .srcOffset = 0,
      .dstOffset = 0,
      .size = 256,
   };
   const VkCopyBufferInfo2 copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
      .srcBuffer = hk_buffer_to_handle(buf),
      .dstBuffer = hk_buffer_to_handle(&dst_buf),
      .regionCount = 1,
      .pRegions = &region,
   };
   const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
   };
   const VkBufferMemoryBarrier2 buffer = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = memory.srcStageMask,
      .srcAccessMask = memory.srcAccessMask,
      .dstStageMask = memory.dstStageMask,
      .dstAccessMask = memory.dstAccessMask,
      .buffer = copy.srcBuffer,
      .size = VK_WHOLE_SIZE,
   };
   const VkDependencyInfo deps[] = {
      {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &memory,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &buffer,
      },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(deps); ++i) {
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_g17p_storage_cmd_init(&cmd->g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(cmd, img, 0, 1, 0, 1);
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      hk_CmdCopyBuffer2(cb, &copy);
      assert(cmd->copy_pending.batch.count == 1);
      hk_CmdPipelineBarrier2(cb, &deps[i]);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(!cmd->copy_pending.batch.count);
      assert(cmd->g17p_storage.decompresses.size);
      hk_g17p_storage_cmd_fini(&cmd->g17p_storage);
      free(cmd->copy_regions);
      cmd->copy_regions = NULL;
      vk_object_base_finish(&cmd->vk.base);
   }

   buf->storage_backing_handle = 0;
   dev->samplers.table.bo = NULL;
   vk_object_base_finish(&dst_buf.vk.base);
   hk_DestroyImage(device, storage, NULL);
}

static void
test_compressed_tiled_upload(enum agx_chip chip)
{
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = chip;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
   pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
   pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;

   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
   dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
   dev->vk.dispatch_table.CmdPushDescriptorSetKHR = stub_cmd_push_descriptor_set;
   dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
   dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
   dev->dev = pdev->dev;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   assert(hk_device_init_meta(dev) == VK_SUCCESS);
   VkDevice device = hk_device_to_handle(dev);

   struct hk_buffer buf = {0};
   vk_object_base_init(&dev->vk, &buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   buf.vk.size = 4 * 1024 * 1024;
   buf.vk.device_address = 0x10000000ull;

   hk_g17p_storage_decomp_device_init(dev, chip);
   if (dev->g17p_storage_decomp.enabled) {
      test_tiled_upload_before_decompress(cmd, pool, dev, &buf);
      test_copy_pending_before_buf_alias_decompress(cmd, pool, dev, &buf);
   }
   hk_g17p_storage_decomp_device_finish(dev);

   const struct {
      VkFormat format;
      uint32_t block_B;
   } formats[] = {
      { VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8 },
      { VK_FORMAT_BC7_UNORM_BLOCK, 16 },
   };

   const struct {
      uint32_t img_w, img_h, mip_levels;
      uint32_t level;
      uint32_t off_x, off_y, ext_w, ext_h;
      uint32_t buf_off, row_len;
      bool expect_tiled;
   } cases[] = {
      /* Aligned & unaligned extents, full images, mip chains, and offsets. */
      {  64,  64, 1, 0,  0,  0,  64,  64,   0,   0, true  },
      { 128,  64, 1, 0,  0,  0, 128,  64,   0,   0, true  },
      {  96,  96, 1, 0,  0,  0,  96,  96,   0,   0, true  },
      { 256, 256, 9, 0,  0,  0, 256, 256,   0,   0, true  },
      { 256, 256, 9, 1,  0,  0, 128, 128,   0,   0, true  },
      { 256, 256, 9, 2,  0,  0,  64,  64,   0,   0, true  },
      { 256, 256, 9, 3,  0,  0,  32,  32,   0,   0, true  },
      /* Small tail mips (< 8x8 blocks -> area_log2 < 6) use tiled upload. */
      { 256, 256, 9, 4,  0,  0,  16,  16,   0,   0, true  },
      { 256, 256, 9, 5,  0,  0,   8,   8,   0,   0, true  },
      { 256, 256, 9, 6,  0,  0,   4,   4,   0,   0, true  },
      /* Non-zero block-aligned offsets, custom row length, non-zero buf offset. */
      { 256, 256, 1, 0, 16, 12,  80,  68,  64,  96, true  },
      {  96,  96, 1, 0,  8,  4,  40,  44,  32,  48, true  },
   };

   for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
      for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
         VkImageCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = formats[f].format,
            .extent = { cases[c].img_w, cases[c].img_h, 1 },
            .mipLevels = cases[c].mip_levels,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         img->planes[0].addr = 0x20000000ull;

         VkBufferImageCopy2 reg = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = cases[c].buf_off,
            .bufferRowLength = cases[c].row_len,
            .imageSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .mipLevel = cases[c].level,
               .baseArrayLayer = 0,
               .layerCount = 1,
            },
            .imageOffset = { (int32_t)cases[c].off_x, (int32_t)cases[c].off_y, 0 },
            .imageExtent = { cases[c].ext_w, cases[c].ext_h, 1 },
         };
         VkCopyBufferToImageInfo2 b2i = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
            .srcBuffer = hk_buffer_to_handle(&buf),
            .dstImage = img_h,
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &reg,
         };

         reset_counters();
         free(cmd->tiled_upload_regions);
         free(cmd->tiled_upload_attach);
         init_cmd(cmd, pool, dev);
         hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i);
         hk_tiled_upload_pending_drain(cmd);
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(!cmd->state.meta_overlap);

         if (cases[c].expect_tiled) {
            assert(agx2_compute_dispatches == 1);
            assert(copy_image_dispatches == 0);
            assert(last_dispatch_meta_overlap);
            assert(last_meta_key_size == sizeof(struct test_tiled_upload_key));
            assert(last_push_size == sizeof(struct test_tiled_upload_push));
            struct test_tiled_upload_key key;
            struct test_tiled_upload_push push;
            memcpy(&key, last_meta_key_bytes, sizeof(key));
            memcpy(&push, last_push_bytes, sizeof(push));
            assert(key.block_B == formats[f].block_B);
            const uint64_t expected_src =
               buf.vk.device_address + cases[c].buf_off;
            const uint64_t expected_dst =
               img->planes[0].addr +
               ail_get_layer_level_B(&img->planes[0].layout, 0, cases[c].level);
            verify_tiled_upload_bit_exact(&key, last_dispatch_groups, &push,
                                          &img->planes[0].layout,
                                          cases[c].level, expected_src,
                                          expected_dst);
         } else {
            assert(agx2_compute_dispatches == 0);
            assert(copy_image_dispatches == 1);
            assert(last_copy_image_blocksize_B == formats[f].block_B);
         }

         hk_DestroyImage(device, img_h, NULL);
      }

      /* Misaligned source base address falls back cleanly to raw copy. */
      VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = formats[f].format,
         .extent = { 64, 64, 1 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].addr = 0x20000000ull;
      buf.vk.device_address = 0x10000004ull;
      VkBufferImageCopy2 reg = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .imageExtent = { 64, 64, 1 },
      };
      VkCopyBufferToImageInfo2 b2i = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&buf),
         .dstImage = img_h,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &reg,
      };
      reset_counters();
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      init_cmd(cmd, pool, dev);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i);
      hk_tiled_upload_pending_drain(cmd);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(agx2_compute_dispatches == 0);
      assert(copy_image_dispatches == 1);
      assert(last_copy_image_idx == LIBAGX_COPY_IMAGE_0);
      buf.vk.device_address = 0x10000000ull;
      hk_DestroyImage(device, img_h, NULL);
   }

   vk_object_base_finish(&buf.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   hk_device_finish_meta(dev);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

static uint64_t
test_copy_image_offset_pow2(uint32_t x, uint32_t y, uint32_t pitch_B,
                            uint32_t tiles_per_row, uint32_t tile_width_log2,
                            uint32_t tile_height_log2, uint32_t blocksize_B,
                            uint32_t tiled)
{
   if (!tiled)
      return (uint64_t)y * pitch_B + (uint64_t)x * blocksize_B;

   const uint32_t tile_width_el = 1u << tile_width_log2;
   const uint32_t tile_height_el = 1u << tile_height_log2;
   const uint64_t tile_idx =
      (uint64_t)(y >> tile_height_log2) * tiles_per_row +
      (x >> tile_width_log2);
   const uint32_t tile_x = x & (tile_width_el - 1u);
   const uint32_t tile_y = y & (tile_height_el - 1u);
   const uint32_t morton_el =
      test_space_bits(tile_x) | (test_space_bits(tile_y) << 1);
   const uint64_t el_idx =
      (tile_idx << (tile_width_log2 + tile_height_log2)) + morton_el;
   return el_idx * blocksize_B;
}

/* Faithful CPU reference model of src/aurora/libagx/copy.cl:libagx_copy_image,
 * asserting alignment of every vector transfer and strict [lo, hi) bounds
 * before reading or writing real host memory. */
static void
run_libagx_copy_image_ref(const struct recorded_copy_image_launch *launch,
                          uint64_t src_lo, uint64_t src_hi,
                          uint64_t dst_lo, uint64_t dst_hi)
{
   assert(launch->idx >= LIBAGX_COPY_IMAGE_0 &&
          launch->idx <= LIBAGX_COPY_IMAGE_5);
   const uint32_t aligned_width = launch->idx - LIBAGX_COPY_IMAGE_0;
   const struct libagx_copy_image_args *a = &launch->args;
   const uint32_t blk = aligned_width ? (1u << (aligned_width - 1u))
                                      : a->blocksize_B;
   if (aligned_width)
      assert(blk == a->blocksize_B);

   /* Launch padded 8x8 workgroups to exercise the kernel's OOB lane guard. */
   const uint32_t gx_max = align(launch->grid.count[0], 8);
   const uint32_t gy_max = align(launch->grid.count[1], 8);
   const uint32_t gz_max = launch->grid.count[2];
   assert(launch->grid.count[0] == a->width_el);
   assert(launch->grid.count[1] == a->height_el);
   assert(launch->grid.count[2] == a->slice_count);

   for (uint32_t z = 0; z < gz_max; ++z) {
      for (uint32_t y = 0; y < gy_max; ++y) {
         for (uint32_t x = 0; x < gx_max; ++x) {
            if (x >= a->width_el || y >= a->height_el || z >= a->slice_count)
               continue;

            const uint64_t dest_off = test_copy_image_offset_pow2(
               a->dest_x_el + x, a->dest_y_el + y, a->dest_pitch_B,
               a->dest_tiles_per_row, a->dest_tile_width_log2,
               a->dest_tile_height_log2, blk, a->dest_tiled);
            const uint64_t src_off = test_copy_image_offset_pow2(
               a->src_x_el + x, a->src_y_el + y, a->src_pitch_B,
               a->src_tiles_per_row, a->src_tile_width_log2,
               a->src_tile_height_log2, blk, a->src_tiled);

            const uint64_t d_addr =
               a->dest + (uint64_t)z * a->dest_slice_stride_B + dest_off;
            const uint64_t s_addr =
               a->src + (uint64_t)z * a->src_slice_stride_B + src_off;
            assert(s_addr >= src_lo && s_addr + blk <= src_hi);
            assert(d_addr >= dst_lo && d_addr + blk <= dst_hi);

            if (aligned_width) {
               assert(((d_addr | s_addr) & (blk - 1u)) == 0);
            } else {
               const uint64_t align_bits = d_addr | s_addr;
               if (blk == 16 && (align_bits & 15u) == 0) {
                  assert((d_addr & 15u) == 0 && (s_addr & 15u) == 0);
               } else if (blk == 8 && (align_bits & 7u) == 0) {
                  assert((d_addr & 7u) == 0 && (s_addr & 7u) == 0);
               } else if (blk == 4 && (align_bits & 3u) == 0) {
                  assert((d_addr & 3u) == 0 && (s_addr & 3u) == 0);
               } else if (blk == 2 && (align_bits & 1u) == 0) {
                  assert((d_addr & 1u) == 0 && (s_addr & 1u) == 0);
               } else if (blk == 1) {
                  /* byte transfer */
               } else if ((blk & 15u) == 0 && (align_bits & 15u) == 0) {
                  assert((d_addr & 15u) == 0 && (s_addr & 15u) == 0);
               } else if ((blk & 3u) == 0 && (align_bits & 3u) == 0) {
                  assert((d_addr & 3u) == 0 && (s_addr & 3u) == 0);
               } else if ((blk & 1u) == 0 && (align_bits & 1u) == 0) {
                  assert((d_addr & 1u) == 0 && (s_addr & 1u) == 0);
               }
            }

            memcpy((uint8_t *)(uintptr_t)d_addr,
                   (const uint8_t *)(uintptr_t)s_addr, blk);
         }
      }
   }
}

static uint8_t
test_mip_byte_pattern(uint32_t case_id, uint32_t mip, uint32_t by, uint32_t bx,
                      uint32_t byte_i)
{
   const uint32_t v =
      (case_id * 37u + mip * 53u + by * 131u + bx * 19u + byte_i * 7u + 0x11u) &
      0xffu;
   /* Avoid matching any of the sentinel canary bytes (0xA5, 0x5A, 0xCD). */
   return (v == 0xa5u || v == 0x5au || v == 0xcdu) ? (uint8_t)(v ^ 0x03u)
                                                    : (uint8_t)v;
}

static uint64_t
test_ail_morton_block_off(const struct ail_layout *layout, uint32_t level,
                          uint32_t bx, uint32_t by, uint32_t block_B)
{
   const struct ail_tile tile = layout->tilesize_el[level];
   const uint32_t twl = util_logbase2(tile.width_el);
   const uint32_t thl = util_logbase2(tile.height_el);
   const uint32_t tpr =
      (layout->stride_el[level] + tile.width_el - 1u) >> twl;
   return ail_get_layer_level_B(layout, 0, level) +
          test_copy_image_offset_pow2(bx, by, 0, tpr, twl, thl, block_B, 1);
}

/* End-to-end verification of the bounded app-compatibility fallback for
 * spec-invalid unaligned bufferOffset uploads/readbacks (VUID-07975, e.g.
 * stock RTX Remix / HL2 RTX streaming .rtex.dds with 148-byte DDS+DX10 header):
 *  - Verifies exact copied bytes across all 5 mip levels for BC7/BC5/BC4 and
 *    uncompressed RGBA8/RGBA16F/RGBA32F (both B2I and I2B) with guard canaries.
 *  - Verifies the fast block-aligned path remains untouched (aligned controls).
 *  - Verifies OOB bufferOffset+span, invalid rowLength/imageHeight, and
 *    Gen10 losslessly-compressed unaligned uploads fail closed with 0 dispatches.
 */
static void
test_agx3_unaligned_buffer_offset_compat(enum agx_chip chip)
{
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = chip;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
   pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
   pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;

   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
   dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
   dev->vk.dispatch_table.CmdPushDescriptorSetKHR = stub_cmd_push_descriptor_set;
   dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
   dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
   dev->dev = pdev->dev;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   assert(hk_device_init_meta(dev) == VK_SUCCESS);
   VkDevice device = hk_device_to_handle(dev);

   const size_t buf_size = 32768;
   const size_t guard_B = 256;
   uint8_t *src_mem = NULL;
   uint8_t *dst_mem = NULL;
   assert(posix_memalign((void **)&src_mem, 64, buf_size) == 0);
   assert(posix_memalign((void **)&dst_mem, 64, buf_size) == 0);

   struct hk_buffer src_buf = {0}, dst_buf = {0};
   vk_object_base_init(&dev->vk, &src_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   vk_object_base_init(&dev->vk, &dst_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   src_buf.vk.size = buf_size;
   src_buf.vk.device_address = (uint64_t)(uintptr_t)src_mem;
   dst_buf.vk.size = buf_size;
   dst_buf.vk.device_address = (uint64_t)(uintptr_t)dst_mem;

   /* Part A & B: Exact HL2 RTX 5-mip compressed cases (4B-aligned +148B),
    * odd byte-aligned offsets with padded rowLength & inter-mip gaps, AND
    * aligned control cases proving fast aligned tiled upload stays untouched. */
   static const struct {
      VkFormat format;
      uint32_t block_B;
      uint32_t w, h;
      uint64_t unaligned_offs[5];
      uint64_t aligned_offs[5];
      uint32_t row_lens[5];
      uint64_t odd_readback_offs[5];
   } comp_cases[] = {
      {
         /* HL2 RTX BC7 16x16 5 mips (1024 + 148B DDS+DX10 header) */
         VK_FORMAT_BC7_UNORM_BLOCK, 16, 16, 16,
         { 1172, 1428, 1492, 1508, 1524 },
         { 1024, 1280, 1344, 1360, 1376 },
         { 16, 8, 4, 4, 4 },
         { 3, 275, 355, 387, 419 },
      },
      {
         /* HL2 RTX BC5 16x16 5 mips (5120 + 148B DDS+DX10 header) */
         VK_FORMAT_BC5_UNORM_BLOCK, 16, 16, 16,
         { 5268, 5524, 5588, 5604, 5620 },
         { 5120, 5376, 5440, 5456, 5472 },
         { 16, 8, 4, 4, 4 },
         { 17, 289, 369, 401, 433 },
      },
      {
         /* HL2 RTX BC4 16x16 5 mips (10752 + 148B DDS+DX10 header) */
         VK_FORMAT_BC4_UNORM_BLOCK, 8, 16, 16,
         { 10900, 11028, 11060, 11068, 11076 },
         { 10752, 10880, 10912, 10920, 10928 },
         { 16, 8, 4, 4, 4 },
         { 3, 147, 195, 219, 243 },
      },
      {
         /* HL2 RTX BC7 16x8 5 mips (18944 + 148B DDS+DX10 header) */
         VK_FORMAT_BC7_UNORM_BLOCK, 16, 16, 8,
         { 19092, 19220, 19252, 19268, 19284 },
         { 18944, 19072, 19104, 19120, 19136 },
         { 16, 8, 4, 4, 4 },
         { 17, 161, 209, 241, 273 },
      },
      {
         /* Odd byte-aligned BC7 16x16 with padded bufferRowLength > width */
         VK_FORMAT_BC7_UNORM_BLOCK, 16, 16, 16,
         { 3, 355, 467, 515, 563 },
         { 64, 416, 528, 576, 624 },
         { 20, 12, 8, 4, 4 },
         { 17, 369, 481, 529, 577 },
      },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(comp_cases); ++c) {
      VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = comp_cases[c].format,
         .extent = { comp_cases[c].w, comp_cases[c].h, 1 },
         .mipLevels = 5,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      const struct ail_layout *layout = &img->planes[0].layout;
      const size_t img_alloc_B = layout->size_B + 2 * guard_B;
      uint8_t *img_raw = NULL;
      assert(posix_memalign((void **)&img_raw, 64, img_alloc_B) == 0);
      uint8_t *img_mem = img_raw + guard_B;
      img->planes[0].addr = (uint64_t)(uintptr_t)img_mem;

      /* Populate source buffer with guard canaries and unique per-mip block
       * payloads at the exact unaligned offsets. */
      memset(src_mem, 0xcd, buf_size);
      memset(img_raw, 0xa5, img_alloc_B);
      uint8_t *written_mask = calloc(layout->size_B, 1);
      assert(written_mask != NULL);

      VkBufferImageCopy2 b2i_regions[5];
      VkBufferImageCopy2 i2b_4b_regions[5];
      VkBufferImageCopy2 i2b_odd_regions[5];
      VkBufferImageCopy2 aligned_regions[5];

      for (uint32_t mip = 0; mip < 5; ++mip) {
         const uint32_t mw = MAX2(comp_cases[c].w >> mip, 1u);
         const uint32_t mh = MAX2(comp_cases[c].h >> mip, 1u);
         const uint32_t bx_n = DIV_ROUND_UP(mw, 4u);
         const uint32_t by_n = DIV_ROUND_UP(mh, 4u);
         const uint32_t row_blk = DIV_ROUND_UP(comp_cases[c].row_lens[mip], 4u);
         const uint32_t row_stride_B = row_blk * comp_cases[c].block_B;

         for (uint32_t by = 0; by < by_n; ++by) {
            for (uint32_t bx = 0; bx < bx_n; ++bx) {
               const size_t off = (size_t)comp_cases[c].unaligned_offs[mip] +
                                  (size_t)by * row_stride_B +
                                  (size_t)bx * comp_cases[c].block_B;
               for (uint32_t k = 0; k < comp_cases[c].block_B; ++k) {
                  src_mem[off + k] = test_mip_byte_pattern(c, mip, by, bx, k);
               }
            }
         }

         b2i_regions[mip] = (VkBufferImageCopy2){
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = comp_cases[c].unaligned_offs[mip],
            .bufferRowLength = comp_cases[c].row_lens[mip],
            .bufferImageHeight = 0,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1 },
            .imageOffset = { 0, 0, 0 },
            .imageExtent = { mw, mh, 1 },
         };
         i2b_4b_regions[mip] = b2i_regions[mip];
         i2b_odd_regions[mip] = b2i_regions[mip];
         i2b_odd_regions[mip].bufferOffset = comp_cases[c].odd_readback_offs[mip];
         aligned_regions[mip] = b2i_regions[mip];
         aligned_regions[mip].bufferOffset = comp_cases[c].aligned_offs[mip];
      }

      /* 1. Unaligned 5-mip B2I upload: must skip tiled upload fast path,
       * dispatch LIBAGX_COPY_IMAGE_0 for all 5 mips, copy exact block bytes,
       * and leave every guard/padding canary byte intact. */
      const VkCopyBufferToImageInfo2 b2i_unaligned = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&src_buf),
         .dstImage = img_h,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 5,
         .pRegions = b2i_regions,
      };
      reset_counters();
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      init_cmd(cmd, pool, dev);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_unaligned);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(cmd->tiled_upload_pending.count == 0);
      assert(agx2_compute_dispatches == 0);
      assert(copy_image_dispatches == 5);
      assert(copy_image_launch_count == 5);
      for (uint32_t mip = 0; mip < 5; ++mip) {
         assert(copy_image_launches[mip].idx == LIBAGX_COPY_IMAGE_0);
         run_libagx_copy_image_ref(
            &copy_image_launches[mip], (uint64_t)(uintptr_t)src_mem,
            (uint64_t)(uintptr_t)(src_mem + buf_size),
            (uint64_t)(uintptr_t)img_mem,
            (uint64_t)(uintptr_t)(img_mem + layout->size_B));
      }

      /* Verify bit-exact image contents at every block of all 5 mip levels. */
      for (uint32_t mip = 0; mip < 5; ++mip) {
         const uint32_t mw = MAX2(comp_cases[c].w >> mip, 1u);
         const uint32_t mh = MAX2(comp_cases[c].h >> mip, 1u);
         const uint32_t bx_n = DIV_ROUND_UP(mw, 4u);
         const uint32_t by_n = DIV_ROUND_UP(mh, 4u);
         for (uint32_t by = 0; by < by_n; ++by) {
            for (uint32_t bx = 0; bx < bx_n; ++bx) {
               const uint64_t dst_off = test_ail_morton_block_off(
                  layout, mip, bx, by, comp_cases[c].block_B);
               assert(dst_off + comp_cases[c].block_B <= layout->size_B);
               for (uint32_t k = 0; k < comp_cases[c].block_B; ++k) {
                  assert(img_mem[dst_off + k] ==
                         test_mip_byte_pattern(c, mip, by, bx, k));
                  written_mask[dst_off + k] = 1;
               }
            }
         }
      }
      /* Verify leading/trailing guards and every untouched byte in img_mem. */
      for (size_t i = 0; i < guard_B; ++i) {
         assert(img_raw[i] == 0xa5u);
         assert(img_raw[guard_B + layout->size_B + i] == 0xa5u);
      }
      for (size_t i = 0; i < layout->size_B; ++i) {
         if (!written_mask[i])
            assert(img_mem[i] == 0xa5u);
      }

      /* 2. Unaligned 5-mip I2B readback at both 4B-aligned and odd offsets. */
      const VkBufferImageCopy2 *i2b_sets[2] = { i2b_4b_regions, i2b_odd_regions };
      for (unsigned s = 0; s < 2; ++s) {
         memset(dst_mem, 0x5a, buf_size);
         uint8_t *dst_mask = calloc(buf_size, 1);
         assert(dst_mask != NULL);
         const VkCopyImageToBufferInfo2 i2b = {
            .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
            .srcImage = img_h,
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstBuffer = hk_buffer_to_handle(&dst_buf),
            .regionCount = 5,
            .pRegions = i2b_sets[s],
         };
         reset_counters();
         free(cmd->tiled_upload_regions);
         free(cmd->tiled_upload_attach);
         init_cmd(cmd, pool, dev);
         hk_CmdCopyImageToBuffer2(hk_cmd_buffer_to_handle(cmd), &i2b);
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(copy_image_dispatches == 5);
         assert(copy_image_launch_count == 5);
         for (uint32_t mip = 0; mip < 5; ++mip) {
            assert(copy_image_launches[mip].idx == LIBAGX_COPY_IMAGE_0);
            run_libagx_copy_image_ref(
               &copy_image_launches[mip], (uint64_t)(uintptr_t)img_mem,
               (uint64_t)(uintptr_t)(img_mem + layout->size_B),
               (uint64_t)(uintptr_t)dst_mem,
               (uint64_t)(uintptr_t)(dst_mem + buf_size));

            const uint32_t mw = MAX2(comp_cases[c].w >> mip, 1u);
            const uint32_t mh = MAX2(comp_cases[c].h >> mip, 1u);
            const uint32_t bx_n = DIV_ROUND_UP(mw, 4u);
            const uint32_t by_n = DIV_ROUND_UP(mh, 4u);
            const uint32_t row_blk =
               DIV_ROUND_UP(comp_cases[c].row_lens[mip], 4u);
            const uint32_t row_stride_B = row_blk * comp_cases[c].block_B;
            for (uint32_t by = 0; by < by_n; ++by) {
               for (uint32_t bx = 0; bx < bx_n; ++bx) {
                  const size_t off = (size_t)i2b_sets[s][mip].bufferOffset +
                                     (size_t)by * row_stride_B +
                                     (size_t)bx * comp_cases[c].block_B;
                  for (uint32_t k = 0; k < comp_cases[c].block_B; ++k) {
                     assert(dst_mem[off + k] ==
                            test_mip_byte_pattern(c, mip, by, bx, k));
                     dst_mask[off + k] = 1;
                  }
               }
            }
         }
         for (size_t i = 0; i < buf_size; ++i) {
            if (!dst_mask[i])
               assert(dst_mem[i] == 0x5au);
         }
         free(dst_mask);
      }

      /* 3. Aligned control case: B2I must stay on the fast tiled-upload path
       * and I2B must stay on the specialized aligned LIBAGX_COPY_IMAGE_4/5. */
      const VkCopyBufferToImageInfo2 b2i_aligned = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&src_buf),
         .dstImage = img_h,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 5,
         .pRegions = aligned_regions,
      };
      reset_counters();
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      init_cmd(cmd, pool, dev);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_aligned);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(cmd->tiled_upload_pending.count == 5);
      assert(copy_image_dispatches == 0);
      hk_tiled_upload_pending_drain(cmd);
      assert(agx2_compute_dispatches == 1);

      memset(dst_mem, 0x5a, buf_size);
      const VkCopyImageToBufferInfo2 i2b_aligned = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
         .srcImage = img_h,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstBuffer = hk_buffer_to_handle(&dst_buf),
         .regionCount = 5,
         .pRegions = aligned_regions,
      };
      reset_counters();
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImageToBuffer2(hk_cmd_buffer_to_handle(cmd), &i2b_aligned);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(copy_image_dispatches == 5);
      const unsigned expected_aligned_idx =
         comp_cases[c].block_B == 16 ? LIBAGX_COPY_IMAGE_5 : LIBAGX_COPY_IMAGE_4;
      for (uint32_t mip = 0; mip < 5; ++mip) {
         assert(copy_image_launches[mip].idx == expected_aligned_idx);
         run_libagx_copy_image_ref(
            &copy_image_launches[mip], (uint64_t)(uintptr_t)img_mem,
            (uint64_t)(uintptr_t)(img_mem + layout->size_B),
            (uint64_t)(uintptr_t)dst_mem,
            (uint64_t)(uintptr_t)(dst_mem + buf_size));
         const uint32_t mw = MAX2(comp_cases[c].w >> mip, 1u);
         const uint32_t mh = MAX2(comp_cases[c].h >> mip, 1u);
         const uint32_t bx_n = DIV_ROUND_UP(mw, 4u);
         const uint32_t by_n = DIV_ROUND_UP(mh, 4u);
         const uint32_t row_blk =
            DIV_ROUND_UP(comp_cases[c].row_lens[mip], 4u);
         const uint32_t row_stride_B = row_blk * comp_cases[c].block_B;
         for (uint32_t by = 0; by < by_n; ++by) {
            for (uint32_t bx = 0; bx < bx_n; ++bx) {
               const size_t off = (size_t)aligned_regions[mip].bufferOffset +
                                  (size_t)by * row_stride_B +
                                  (size_t)bx * comp_cases[c].block_B;
               for (uint32_t k = 0; k < comp_cases[c].block_B; ++k) {
                  assert(dst_mem[off + k] ==
                         test_mip_byte_pattern(c, mip, by, bx, k));
               }
            }
         }
      }

      /* 4. OOB & invalid parameter rejections on multi-mip compressed copies. */
      {
         const uint64_t last_off = b2i_regions[4].bufferOffset;
         const uint64_t last_span = comp_cases[c].block_B;
         src_buf.vk.size = last_off + last_span - 1; /* off-by-1 OOB on mip 4 */
         reset_counters();
         free(cmd->tiled_upload_regions);
         free(cmd->tiled_upload_attach);
         init_cmd(cmd, pool, dev);
         hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_unaligned);
         assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
         assert(copy_image_dispatches == 0);
         assert(cmd->tiled_upload_pending.count == 0);
         src_buf.vk.size = buf_size;

         dst_buf.vk.size = last_off + last_span - 1;
         const VkCopyImageToBufferInfo2 i2b_oob = {
            .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
            .srcImage = img_h,
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstBuffer = hk_buffer_to_handle(&dst_buf),
            .regionCount = 5,
            .pRegions = i2b_4b_regions,
         };
         reset_counters();
         free(cmd->tiled_upload_regions);
         free(cmd->tiled_upload_attach);
         init_cmd(cmd, pool, dev);
         hk_CmdCopyImageToBuffer2(hk_cmd_buffer_to_handle(cmd), &i2b_oob);
         assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
         assert(copy_image_dispatches == 0);
         dst_buf.vk.size = buf_size;

         /* Invalid bufferRowLength (< width) must be rejected. */
         VkBufferImageCopy2 bad_reg = b2i_regions[0];
         bad_reg.bufferRowLength = 8;
         const VkCopyBufferToImageInfo2 bad_b2i = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
            .srcBuffer = hk_buffer_to_handle(&src_buf),
            .dstImage = img_h,
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &bad_reg,
         };
         reset_counters();
         free(cmd->tiled_upload_regions);
         free(cmd->tiled_upload_attach);
         init_cmd(cmd, pool, dev);
         hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &bad_b2i);
         assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
         assert(copy_image_dispatches == 0);
      }

      free(written_mask);
      free(img_raw);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Part C: Uncompressed 5-mip B2I + I2B (4B-aligned & odd byte offsets) on
    * non-compressed GPU-tiled images, plus aligned control & OOB rejection. */
   static const struct {
      VkFormat format;
      enum pipe_format pipe_fmt;
      uint32_t block_B;
      uint64_t unaligned_base;
   } uncomp_cases[] = {
      { VK_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM, 4, 3 },
      { VK_FORMAT_R16G16B16A16_SFLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT, 8, 1172 },
      { VK_FORMAT_R32G32B32A32_SFLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT, 16, 1172 },
      { VK_FORMAT_R32G32B32A32_SFLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT, 16, 17 },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(uncomp_cases); ++c) {
      VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = uncomp_cases[c].format,
         .extent = { 16, 16, 1 },
         .mipLevels = 5,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].layout = (struct ail_layout){
         .width_px = 16,
         .height_px = 16,
         .depth_px = 1,
         .levels = 5,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = false,
         .format = uncomp_cases[c].pipe_fmt,
      };
      ail_make_miptree(&img->planes[0].layout);
      const struct ail_layout *layout = &img->planes[0].layout;
      const size_t img_alloc_B = layout->size_B + 2 * guard_B;
      uint8_t *img_raw = NULL;
      assert(posix_memalign((void **)&img_raw, 64, img_alloc_B) == 0);
      uint8_t *img_mem = img_raw + guard_B;
      img->planes[0].addr = (uint64_t)(uintptr_t)img_mem;

      memset(src_mem, 0xcd, buf_size);
      memset(img_raw, 0xa5, img_alloc_B);
      memset(dst_mem, 0x5a, buf_size);
      uint8_t *written_mask = calloc(layout->size_B, 1);
      uint8_t *dst_mask = calloc(buf_size, 1);
      assert(written_mask && dst_mask);

      VkBufferImageCopy2 unaligned_regs[5];
      VkBufferImageCopy2 aligned_regs[5];
      uint64_t cursor_u = uncomp_cases[c].unaligned_base;
      uint64_t cursor_a = 1024;
      for (uint32_t mip = 0; mip < 5; ++mip) {
         const uint32_t mw = MAX2(16u >> mip, 1u);
         const uint32_t mh = MAX2(16u >> mip, 1u);
         const uint32_t row_B = mw * uncomp_cases[c].block_B;
         for (uint32_t y = 0; y < mh; ++y) {
            for (uint32_t x = 0; x < mw; ++x) {
               const size_t off =
                  (size_t)cursor_u + (size_t)y * row_B +
                  (size_t)x * uncomp_cases[c].block_B;
               for (uint32_t k = 0; k < uncomp_cases[c].block_B; ++k) {
                  src_mem[off + k] =
                     test_mip_byte_pattern(c + 16u, mip, y, x, k);
               }
            }
         }
         unaligned_regs[mip] = (VkBufferImageCopy2){
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = cursor_u,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1 },
            .imageExtent = { mw, mh, 1 },
         };
         aligned_regs[mip] = unaligned_regs[mip];
         aligned_regs[mip].bufferOffset = cursor_a;
         /* Leave 16B canary gap between mip regions. */
         cursor_u += (uint64_t)mh * row_B + 16u;
         cursor_a += (uint64_t)mh * row_B + 16u;
      }

      /* Unaligned uncompressed 5-mip B2I. */
      const VkCopyBufferToImageInfo2 b2i_u = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&src_buf),
         .dstImage = img_h,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 5,
         .pRegions = unaligned_regs,
      };
      reset_counters();
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      init_cmd(cmd, pool, dev);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_u);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(cmd->tiled_upload_pending.count == 0);
      assert(agx2_compute_dispatches == 0);
      assert(copy_image_dispatches == 5);
      for (uint32_t mip = 0; mip < 5; ++mip) {
         assert(copy_image_launches[mip].idx == LIBAGX_COPY_IMAGE_0);
         run_libagx_copy_image_ref(
            &copy_image_launches[mip], (uint64_t)(uintptr_t)src_mem,
            (uint64_t)(uintptr_t)(src_mem + buf_size),
            (uint64_t)(uintptr_t)img_mem,
            (uint64_t)(uintptr_t)(img_mem + layout->size_B));
      }
      for (uint32_t mip = 0; mip < 5; ++mip) {
         const uint32_t mw = MAX2(16u >> mip, 1u);
         const uint32_t mh = MAX2(16u >> mip, 1u);
         for (uint32_t y = 0; y < mh; ++y) {
            for (uint32_t x = 0; x < mw; ++x) {
               const uint64_t dst_off = test_ail_morton_block_off(
                  layout, mip, x, y, uncomp_cases[c].block_B);
               for (uint32_t k = 0; k < uncomp_cases[c].block_B; ++k) {
                  assert(img_mem[dst_off + k] ==
                         test_mip_byte_pattern(c + 16u, mip, y, x, k));
                  written_mask[dst_off + k] = 1;
               }
            }
         }
      }
      for (size_t i = 0; i < guard_B; ++i) {
         assert(img_raw[i] == 0xa5u);
         assert(img_raw[guard_B + layout->size_B + i] == 0xa5u);
      }
      for (size_t i = 0; i < layout->size_B; ++i) {
         if (!written_mask[i])
            assert(img_mem[i] == 0xa5u);
      }

      /* Unaligned uncompressed 5-mip I2B round-trip. */
      const VkCopyImageToBufferInfo2 i2b_u = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
         .srcImage = img_h,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstBuffer = hk_buffer_to_handle(&dst_buf),
         .regionCount = 5,
         .pRegions = unaligned_regs,
      };
      reset_counters();
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImageToBuffer2(hk_cmd_buffer_to_handle(cmd), &i2b_u);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(copy_image_dispatches == 5);
      for (uint32_t mip = 0; mip < 5; ++mip) {
         assert(copy_image_launches[mip].idx == LIBAGX_COPY_IMAGE_0);
         run_libagx_copy_image_ref(
            &copy_image_launches[mip], (uint64_t)(uintptr_t)img_mem,
            (uint64_t)(uintptr_t)(img_mem + layout->size_B),
            (uint64_t)(uintptr_t)dst_mem,
            (uint64_t)(uintptr_t)(dst_mem + buf_size));
         const uint32_t mw = MAX2(16u >> mip, 1u);
         const uint32_t mh = MAX2(16u >> mip, 1u);
         const uint32_t row_B = mw * uncomp_cases[c].block_B;
         for (uint32_t y = 0; y < mh; ++y) {
            for (uint32_t x = 0; x < mw; ++x) {
               const size_t off = (size_t)unaligned_regs[mip].bufferOffset +
                                  (size_t)y * row_B +
                                  (size_t)x * uncomp_cases[c].block_B;
               for (uint32_t k = 0; k < uncomp_cases[c].block_B; ++k) {
                  assert(dst_mem[off + k] ==
                         test_mip_byte_pattern(c + 16u, mip, y, x, k));
                  dst_mask[off + k] = 1;
               }
            }
         }
      }
      for (size_t i = 0; i < buf_size; ++i) {
         if (!dst_mask[i])
            assert(dst_mem[i] == 0x5au);
      }

      /* Aligned uncompressed controls stay on fast tiled-upload (B2I) and
       * hk_meta_copy_image_to_buffer2 (I2B). */
      const VkCopyBufferToImageInfo2 b2i_a = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&src_buf),
         .dstImage = img_h,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 5,
         .pRegions = aligned_regs,
      };
      reset_counters();
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      init_cmd(cmd, pool, dev);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_a);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(cmd->tiled_upload_pending.count == 5);
      assert(copy_image_dispatches == 0);

      const VkCopyImageToBufferInfo2 i2b_a = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
         .srcImage = img_h,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstBuffer = hk_buffer_to_handle(&dst_buf),
         .regionCount = 5,
         .pRegions = aligned_regs,
      };
      reset_counters();
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImageToBuffer2(hk_cmd_buffer_to_handle(cmd), &i2b_a);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(copy_image_dispatches == 0);
      assert(agx2_compute_dispatches == 5);

      /* Unaligned + OOB uncompressed B2I and I2B must fail closed without
       * falling through to unaligned vk_meta or hk_meta_copy_image_to_buffer2. */
      const uint64_t last_u_end =
         unaligned_regs[4].bufferOffset + uncomp_cases[c].block_B;
      src_buf.vk.size = last_u_end - 1;
      reset_counters();
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      init_cmd(cmd, pool, dev);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_u);
      assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
      assert(copy_image_dispatches == 0);
      assert(agx2_compute_dispatches == 0);
      assert(vk_meta_copy_buf2img_gfx_calls == 0);
      src_buf.vk.size = buf_size;

      dst_buf.vk.size = last_u_end - 1;
      reset_counters();
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImageToBuffer2(hk_cmd_buffer_to_handle(cmd), &i2b_u);
      assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
      assert(copy_image_dispatches == 0);
      assert(agx2_compute_dispatches == 0);
      dst_buf.vk.size = buf_size;

      free(dst_mask);
      free(written_mask);
      free(img_raw);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Part D: Gen10 losslessly-compressed RGBA8 images must strictly reject
    * unaligned bufferOffset (never emitting unaligned nir_load_global in
    * hk_agx3_compressed_buffer_to_image or vk_meta_copy_buffer_to_image),
    * while aligned uploads remain on hk_agx3_compressed_buffer_to_image. */
   if (hk_agx3_compressed_buf2img_chip_supported(chip)) {
      VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = { 64, 64, 1 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      };
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(img->planes[0].layout.compressed);
      img->planes[0].addr = 0x20000000ull;

      for (uint64_t off = 1; off <= 3; ++off) {
         const VkBufferImageCopy2 reg = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = off,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageExtent = { 64, 64, 1 },
         };
         const VkCopyBufferToImageInfo2 b2i = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
            .srcBuffer = hk_buffer_to_handle(&src_buf),
            .dstImage = img_h,
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &reg,
         };
         reset_counters();
         free(cmd->tiled_upload_regions);
         free(cmd->tiled_upload_attach);
         init_cmd(cmd, pool, dev);
         hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i);
         assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
         assert(agx2_compute_dispatches == 0);
         assert(vk_meta_copy_buf2img_gfx_calls == 0);
         assert(copy_image_dispatches == 0);
      }

      const VkBufferImageCopy2 aligned_reg = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .bufferOffset = 0,
         .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .imageExtent = { 64, 64, 1 },
      };
      const VkCopyBufferToImageInfo2 b2i_ok = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&src_buf),
         .dstImage = img_h,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &aligned_reg,
      };
      reset_counters();
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);
      init_cmd(cmd, pool, dev);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_ok);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(agx2_compute_dispatches == 1);
      assert(vk_meta_copy_buf2img_gfx_calls == 0);

      /* Mirroring the upload gate: Gen10 losslessly-compressed RGBA8 readbacks
       * with unaligned bufferOffset must fail closed with zero dispatches
       * instead of falling through to hk_meta_copy_image_to_buffer2. */
      for (uint64_t off = 1; off <= 3; ++off) {
         const VkBufferImageCopy2 reg = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = off,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageExtent = { 64, 64, 1 },
         };
         const VkCopyImageToBufferInfo2 i2b = {
            .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
            .srcImage = img_h,
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstBuffer = hk_buffer_to_handle(&dst_buf),
            .regionCount = 1,
            .pRegions = &reg,
         };
         reset_counters();
         free(cmd->tiled_upload_regions);
         free(cmd->tiled_upload_attach);
         init_cmd(cmd, pool, dev);
         hk_CmdCopyImageToBuffer2(hk_cmd_buffer_to_handle(cmd), &i2b);
         assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
         assert(agx2_compute_dispatches == 0);
         assert(compute_dispatch_count == 0);
         assert(copy_image_dispatches == 0);
      }

      /* Unsupported srcImageLayout with unaligned bufferOffset must also fail
       * closed instead of falling through to hk_meta_copy_image_to_buffer2. */
      {
         const VkBufferImageCopy2 reg = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = 1,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageExtent = { 64, 64, 1 },
         };
         const VkCopyImageToBufferInfo2 i2b_bad_layout = {
            .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
            .srcImage = img_h,
            .srcImageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .dstBuffer = hk_buffer_to_handle(&dst_buf),
            .regionCount = 1,
            .pRegions = &reg,
         };
         reset_counters();
         free(cmd->tiled_upload_regions);
         free(cmd->tiled_upload_attach);
         init_cmd(cmd, pool, dev);
         hk_CmdCopyImageToBuffer2(hk_cmd_buffer_to_handle(cmd), &i2b_bad_layout);
         assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
         assert(agx2_compute_dispatches == 0);
         assert(compute_dispatch_count == 0);
         assert(copy_image_dispatches == 0);
      }

      hk_DestroyImage(device, img_h, NULL);

      /* Gen10 losslessly-compressed B10G11R11 and depth (D32_SFLOAT) readbacks
       * with unaligned bufferOffset must also fail closed with zero dispatches. */
      const struct {
         VkFormat format;
         VkImageUsageFlags usage;
         VkImageAspectFlags aspect;
      } extra_reject[] = {
         { VK_FORMAT_B10G11R11_UFLOAT_PACK32,
           VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
           VK_IMAGE_ASPECT_COLOR_BIT },
         { VK_FORMAT_D32_SFLOAT,
           VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
           VK_IMAGE_ASPECT_DEPTH_BIT },
      };
      for (unsigned e = 0; e < ARRAY_SIZE(extra_reject); ++e) {
         VkImageCreateInfo eci = ci;
         eci.format = extra_reject[e].format;
         eci.usage = extra_reject[e].usage;
         VkImage eimg_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &eci, NULL, &eimg_h) == VK_SUCCESS);
         struct hk_image *eimg = hk_image_from_handle(eimg_h);
         eimg->planes[0].addr = 0x20000000ull;

         for (uint64_t off = 1; off <= 3; ++off) {
            const VkBufferImageCopy2 reg = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
               .bufferOffset = off,
               .imageSubresource = { extra_reject[e].aspect, 0, 0, 1 },
               .imageExtent = { 64, 64, 1 },
            };
            const VkCopyImageToBufferInfo2 i2b = {
               .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
               .srcImage = eimg_h,
               .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               .dstBuffer = hk_buffer_to_handle(&dst_buf),
               .regionCount = 1,
               .pRegions = &reg,
            };
            reset_counters();
            free(cmd->tiled_upload_regions);
            free(cmd->tiled_upload_attach);
            init_cmd(cmd, pool, dev);
            hk_CmdCopyImageToBuffer2(hk_cmd_buffer_to_handle(cmd), &i2b);
            assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
            assert(agx2_compute_dispatches == 0);
            assert(compute_dispatch_count == 0);
            assert(copy_image_dispatches == 0);
         }
         hk_DestroyImage(device, eimg_h, NULL);
      }
   }

   free(cmd->tiled_upload_regions);
   free(cmd->tiled_upload_attach);
   vk_object_base_finish(&src_buf.vk.base);
   vk_object_base_finish(&dst_buf.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   hk_device_finish_meta(dev);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(dst_mem);
   free(src_mem);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

/* Reference model of the 4x-vectorized libagx_fill_uint4 kernel in copy.cl,
 * verifying exact 64B stores and 1..3 uint4 tail clamping with zero OOB writes.
 */
static void
run_fill_uint4_ref_kernel(uint32_t *buf, uint32_t layer_stride_uint4,
                          uint32_t count_uint4, const uint32_t val[4],
                          uint32_t grid_x, uint32_t grid_y)
{
   /* Include padded workgroup tail threads to verify the kernel bounds check
    * protects memory even if launched with extra lanes beyond grid_x. */
   const uint32_t launched_x = align(grid_x, 4);
   for (uint32_t gy = 0; gy < grid_y; ++gy) {
      for (uint32_t gx = 0; gx < launched_x; ++gx) {
         if (count_uint4 == 0u || gx > ((count_uint4 - 1u) >> 2))
            continue;

         const uint32_t base = gx * 4u;
         const uint32_t rem = count_uint4 - base;
         const uint32_t offs = gy * layer_stride_uint4 + base;

         if (rem >= 4u) {
            for (unsigned k = 0; k < 4; ++k)
               memcpy(buf + (offs + k) * 4u, val, 16);
         } else {
            memcpy(buf + offs * 4u, val, 16);
            if (rem >= 2u)
               memcpy(buf + (offs + 1u) * 4u, val, 16);
            if (rem >= 3u)
               memcpy(buf + (offs + 2u) * 4u, val, 16);
         }
      }
   }
}

static void
test_fill_uint4_vectorized_64b_tails(void)
{
   /* Overflow-free thread count checks including boundaries and UINT32_MAX. */
   assert(agx_fill_uint4_threads_x(0) == 0);
   assert(agx_fill_uint4_threads_x(1) == 1);
   assert(agx_fill_uint4_threads_x(2) == 1);
   assert(agx_fill_uint4_threads_x(3) == 1);
   assert(agx_fill_uint4_threads_x(4) == 1);
   assert(agx_fill_uint4_threads_x(5) == 2);
   assert(agx_fill_uint4_threads_x(7) == 2);
   assert(agx_fill_uint4_threads_x(8) == 2);
   assert(agx_fill_uint4_threads_x(9) == 3);
   assert(agx_fill_uint4_threads_x(UINT32_MAX - 3u) ==
          (UINT32_C(1) << 30) - 1u);
   assert(agx_fill_uint4_threads_x(UINT32_MAX - 2u) == (UINT32_C(1) << 30));
   assert(agx_fill_uint4_threads_x(UINT32_MAX) == (UINT32_C(1) << 30));
   assert(agx_copy_uint4_threads_x(0) == 0);
   assert(agx_copy_uint4_threads_x(1) == 1);
   assert(agx_copy_uint4_threads_x(4) == 1);
   assert(agx_copy_uint4_threads_x(5) == 2);
   assert(agx_copy_uint4_threads_x(UINT32_MAX - 3u) ==
          (UINT32_C(1) << 30) - 1u);
   assert(agx_copy_uint4_threads_x(UINT32_MAX - 2u) == (UINT32_C(1) << 30));
   assert(agx_copy_uint4_threads_x(UINT32_MAX) == (UINT32_C(1) << 30));

   /* Dispatch grid/args verification on hk_CmdFillBuffer (1D) and
    * hk_clear_image (1D/2D) across all 4x tail boundaries. */
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = AGX_CHIP_G14G;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->dev.chip = AGX_CHIP_G14G;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.pool = &pool->vk;

   struct hk_buffer buf = {0};
   vk_object_base_init(&dev->vk, &buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   struct hk_device_memory fill_mem = {
      .vk.size = 4 * 1024 * 1024, .cover_notes = true,
   };
   simple_mtx_init(&fill_mem.shader_reach.lock, mtx_plain);
   buf.va_bind_mem = &fill_mem;
   buf.va_bind_lo = 4096;
   buf.vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
   buf.vk.size = 2 * 1024 * 1024;
   buf.vk.device_address = UINT64_C(0x40000000);

   const uint32_t tail_counts[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 65537};
   const uint32_t sentinel[4] = {0xdeadbeefu, 0xbaadf00du, 0xfeedfaceu,
                                 0xcafebabeu};
   const uint32_t fill_val[4] = {0x11223344u, 0x11223344u, 0x11223344u,
                                 0x11223344u};

   for (unsigned i = 0; i < ARRAY_SIZE(tail_counts); ++i) {
      const uint32_t n = tail_counts[i];
      reset_counters();
      hk_CmdFillBuffer(hk_cmd_buffer_to_handle(cmd), hk_buffer_to_handle(&buf),
                       0, (VkDeviceSize)n * 16, fill_val[0]);
      assert(!strcmp(hk_cover_range_miss(&fill_mem, 4095, 2), "gpu_written(fill)"));
      assert(!hk_cover_range_miss(&fill_mem, 0, 4096));
      assert(!hk_cover_range_miss(&fill_mem, 4096 + n * 16, 1));
      assert(fill_dispatch_count == 1);
      assert(fill_dispatches[0].grid.count[0] == agx_fill_uint4_threads_x(n));
      assert(fill_dispatches[0].grid.count[1] == 1);
      assert(fill_dispatches[0].args.address == buf.vk.device_address);
      assert(fill_dispatches[0].args.layer_stride_uint4 == 0);
      assert(fill_dispatches[0].args.count_uint4 == n);
      assert(fill_dispatches[0].args.a == fill_val[0]);
      assert(fill_dispatches[0].args.d == fill_val[3]);

      if (n <= 16) {
         /* Verify byte-identical output and zero OOB writes across both
          * single-layer and 3-layer strided fills. */
         const uint32_t stride = 20;
         const uint32_t layers = 3;
         const uint32_t guard = 2;
         uint32_t mem[2 + 3 * 20 + 4][4];
         for (unsigned k = 0; k < ARRAY_SIZE(mem); ++k)
            memcpy(mem[k], sentinel, 16);

         run_fill_uint4_ref_kernel(mem[guard], stride, n, fill_val,
                                   agx_fill_uint4_threads_x(n), layers);

         for (unsigned k = 0; k < guard; ++k)
            assert(memcmp(mem[k], sentinel, 16) == 0);
         for (uint32_t l = 0; l < layers; ++l) {
            for (uint32_t x = 0; x < stride; ++x) {
               const uint32_t *exp = (x < n) ? fill_val : sentinel;
               assert(memcmp(mem[guard + l * stride + x], exp, 16) == 0);
            }
         }
         for (unsigned k = guard + layers * stride; k < ARRAY_SIZE(mem); ++k)
            assert(memcmp(mem[k], sentinel, 16) == 0);
      }
   }

   util_dynarray_fini(&fill_mem.cover_writes);
   simple_mtx_destroy(&fill_mem.shader_reach.lock);
   buf.va_bind_lo = 0;

   /* Small updates take the immediate-write path on an existing stream. */
   struct hk_device_memory update_mem = {.cover_notes = true};
   buf.va_bind_mem = &update_mem;
   struct hk_cs update_cs = {.cmd = cmd, .type = HK_CS_CDM, .sync.kind = HK_SYNC_XFER};
   cmd->current_cs.cs = &update_cs;
   hk_CmdUpdateBuffer(hk_cmd_buffer_to_handle(cmd), hk_buffer_to_handle(&buf),
                      0, sizeof(uint32_t), fill_val);
   assert(update_mem.cover_gpu_written && update_cs.imm_writes.size);
   assert(!strcmp(hk_cover_range_miss(&update_mem, 0, 4), "gpu_written(update)"));
   util_dynarray_fini(&update_cs.imm_writes);
   cmd->current_cs.cs = NULL;
   buf.va_bind_mem = NULL;

   /* Also verify count_uint4 == 0 writes nothing. */
   uint32_t zero_mem[8][4];
   for (unsigned k = 0; k < ARRAY_SIZE(zero_mem); ++k)
      memcpy(zero_mem[k], sentinel, 16);
   run_fill_uint4_ref_kernel(zero_mem[0], 0, 0, fill_val, 0, 1);
   for (unsigned k = 0; k < ARRAY_SIZE(zero_mem); ++k)
      assert(memcmp(zero_mem[k], sentinel, 16) == 0);

   /* Verify hk_clear_image on G17P dispatches 4x-reduced thread count with exact
    * count_uint4 for small non-64B-multiple tail counts. */
   pdev->dev.chip = AGX_CHIP_G17P;
   dev->dev.chip = AGX_CHIP_G17P;
   struct hk_image img = {0};
   img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img.vk.format = VK_FORMAT_R32G32B32A32_SFLOAT;
   img.vk.image_type = VK_IMAGE_TYPE_2D;
   img.vk.extent = (VkExtent3D){4, 4, 1};
   img.vk.mip_levels = 1;
   img.vk.array_layers = 2;
   img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   img.plane_count = 1;
   img.planes[0].addr = UINT64_C(0x80000000);
   img.planes[0].layout = (struct ail_layout){
      .width_px = 4,
      .height_px = 4,
      .depth_px = 2,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&img.planes[0].layout);
   const uint32_t img_tail_counts[] = {1, 2, 3, 4, 5, 7, 8, 9};
   VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 2,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(img_tail_counts); ++i) {
      const uint32_t n = img_tail_counts[i];
      img.planes[0].layout.level_offsets_B[0] = 0;
      img.planes[0].layout.level_offsets_B[1] = (uint64_t)n * 16;
      img.planes[0].layout.size_B = (uint64_t)n * 16;
      img.planes[0].layout.layer_stride_B = (uint64_t)(n + 3) * 16;
      reset_counters();
      hk_clear_image(cmd, &img, PIPE_FORMAT_NONE, fill_val, &range, true);
      assert(fill_dispatch_count == 1);
      assert(fill_dispatches[0].grid.count[0] == agx_fill_uint4_threads_x(n));
      assert(fill_dispatches[0].grid.count[1] == 2);
      assert(fill_dispatches[0].args.count_uint4 == n);
      assert(fill_dispatches[0].args.layer_stride_uint4 == n + 3);
   }

   /* Verify hk_clear_image preserves both 32-bit halves of 64-bit integer
    * clears (R64_UINT and R64_SINT) for both uncompressed fills and compressed
    * fast clears. */
   const enum pipe_format r64_fmts[] = {
      PIPE_FORMAT_R64_UINT,
      PIPE_FORMAT_R64_SINT,
   };
   const VkFormat r64_vk_fmts[] = {
      VK_FORMAT_R64_UINT,
      VK_FORMAT_R64_SINT,
   };
   const uint32_t r64_val[4] = {0x7fffffffu, 0xffffffffu, 0x11111111u, 0x22222222u};
   for (unsigned fi = 0; fi < ARRAY_SIZE(r64_fmts); ++fi) {
      for (unsigned comp = 0; comp < 2; ++comp) {
         struct hk_image r64_img = {0};
         r64_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
         r64_img.vk.format = r64_vk_fmts[fi];
         r64_img.vk.image_type = VK_IMAGE_TYPE_2D;
         r64_img.vk.extent = (VkExtent3D){32, 32, 1};
         r64_img.vk.mip_levels = 1;
         r64_img.vk.array_layers = 1;
         r64_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
         r64_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
         r64_img.plane_count = 1;
         r64_img.planes[0].addr = UINT64_C(0x90000000);
         r64_img.planes[0].layout = (struct ail_layout){
            .width_px = 32,
            .height_px = 32,
            .depth_px = 1,
            .levels = 1,
            .sample_count_sa = 1,
            .tiling = AIL_TILING_GPU,
            .compressed = comp != 0,
            .format = r64_fmts[fi],
         };
         ail_make_miptree(&r64_img.planes[0].layout);
         VkImageSubresourceRange r64_range = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
         };
         reset_counters();
         hk_clear_image(cmd, &r64_img, PIPE_FORMAT_NONE, r64_val, &r64_range, true);
         if (ail_is_level_logically_compressed(&r64_img.planes[0].layout, 0)) {
            assert(fast_clear_dispatch_count == 1);
            assert(fill_dispatch_count == 0);
            assert(fast_clear_dispatches[0].args.a == r64_val[0]);
            assert(fast_clear_dispatches[0].args.b == r64_val[1]);
            assert(fast_clear_dispatches[0].args.c == r64_val[0]);
            assert(fast_clear_dispatches[0].args.d == r64_val[1]);
            assert(fast_clear_dispatches[0].args.solid_mode ==
                   (uint32_t)ail_tile_mode_solid(r64_fmts[fi]));
         } else {
            assert(fill_dispatch_count == 1);
            assert(fast_clear_dispatch_count == 0);
            assert(fill_dispatches[0].args.a == r64_val[0]);
            assert(fill_dispatches[0].args.b == r64_val[1]);
            assert(fill_dispatches[0].args.c == r64_val[0]);
            assert(fill_dispatches[0].args.d == r64_val[1]);
         }
      }
   }

   vk_object_base_finish(&buf.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

static void
test_m5_compressed_copy_avoids_raw_cdm(void)
{
   const struct {
      enum agx_chip chip;
      VkFormat format;
      bool compressed;
      bool expect_gfx;
      bool expect_gen10_copy;
   } cases[] = {
      /* Gen10 compressed colour avoids raw CDM and takes Gen10 compressed PBE
       * compute copy instead of a graphics render pass. */
      { AGX_CHIP_G17S, VK_FORMAT_R32_SFLOAT, true,  false, true  },
      { AGX_CHIP_G18G, VK_FORMAT_R32_SFLOAT, true,  false, true  },
      /* Gen10 compressed depth cannot use colour PBE and still avoids raw CDM. */
      { AGX_CHIP_G17S, VK_FORMAT_D32_SFLOAT, true,  true,  false },
      { AGX_CHIP_G17S, VK_FORMAT_R32_SFLOAT, false, false, false },
      { AGX_CHIP_G17P, VK_FORMAT_R32_SFLOAT, true,  false, false },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = cases[i].chip;
      pdev->dev.params.num_clusters_total = 4;
      pdev->vk.properties.maxImageDimension3D = 2048;
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;

      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->vk.dispatch_table.CmdPipelineBarrier2 = stub_cmd_pipeline_barrier2;
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      const bool is_depth = vk_format_is_depth_or_stencil(cases[i].format);
      const VkImageAspectFlags aspect =
         is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
      struct hk_image src = {0}, dst = {0};
      struct hk_image *imgs[2] = { &src, &dst };
      for (unsigned j = 0; j < 2; ++j) {
         imgs[j]->vk.base.type = VK_OBJECT_TYPE_IMAGE;
         imgs[j]->vk.format = cases[i].format;
         imgs[j]->vk.image_type = VK_IMAGE_TYPE_2D;
         imgs[j]->vk.extent = (VkExtent3D){ 256, 256, 1 };
         imgs[j]->vk.mip_levels = 1;
         imgs[j]->vk.array_layers = 1;
         imgs[j]->vk.samples = VK_SAMPLE_COUNT_1_BIT;
         imgs[j]->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         imgs[j]->vk.aspects = aspect;
         imgs[j]->vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                             VK_IMAGE_USAGE_SAMPLED_BIT |
                             (is_depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                       : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
         imgs[j]->plane_count = 1;
         imgs[j]->planes[0].layout = (struct ail_layout){
            .width_px = 256,
            .height_px = 256,
            .depth_px = 1,
            .levels = 1,
            .sample_count_sa = 1,
            .tiling = AIL_TILING_GPU,
            .compressed = cases[i].compressed,
            .renderable = cases[i].compressed,
            .policy = ail_layout_policy_for_descriptor_generation(
               agx_chip_descriptor_generation(cases[i].chip)),
            .g18g = agx_chip_is_agx3d(cases[i].chip),
            .format = hk_format_to_pipe_format(cases[i].format),
         };
         ail_make_miptree(&imgs[j]->planes[0].layout);
         assert(imgs[j]->planes[0].layout.compressed == cases[i].compressed);
         imgs[j]->planes[0].addr = 0x40000000ull + (uint64_t)j * 0x1000000ull;
      }

      VkImageCopy2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {
            .aspectMask = aspect,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
         .dstSubresource = {
            .aspectMask = aspect,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
         .extent = { 256, 256, 1 },
      };
      VkCopyImageInfo2 copy_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstImage = hk_image_to_handle(&dst),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &region,
      };

      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &copy_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      if (cases[i].expect_gfx) {
         assert(vk_meta_copy_image_gfx_calls == 1);
         assert(precomp_dispatches == 0);
         assert(agx2_compute_dispatches == 0);
      } else if (cases[i].expect_gen10_copy) {
         assert(vk_meta_copy_image_gfx_calls == 0);
         assert(precomp_dispatches == 0);
         assert(agx2_compute_dispatches == 1);
         assert(last_meta_key_equals("hk-agx3-gen10-copy-image-layout"));
      } else {
         assert(vk_meta_copy_image_gfx_calls == 0);
         assert(precomp_dispatches >= 1 || agx2_compute_dispatches >= 1);
         assert(!last_meta_key_equals("hk-agx3-gen10-copy-image-layout"));
      }

      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }
}

static void
test_gen10_compressed_compute_upload_and_blit(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      const bool gen10 = hk_agx3_compressed_buf2img_chip_supported(chip);
      const enum ail_layout_policy policy =
         ail_layout_policy_for_descriptor_generation(
            agx_chip_descriptor_generation(chip));

      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = chip;
      pdev->dev.params.num_clusters_total = 4;
      pdev->vk.properties.maxImageDimension3D = 2048;
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;

      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->vk.dispatch_table.CmdPipelineBarrier2 = stub_cmd_pipeline_barrier2;
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      struct hk_buffer buf = {0};
      vk_object_base_init(&dev->vk, &buf.vk.base, VK_OBJECT_TYPE_BUFFER);
      buf.vk.size = 4 * 1024 * 1024;
      buf.vk.device_address = UINT64_C(0x100000000);

      /* 1. Multi-layer 2D-array compressed BufferToImage upload:
       *    - 3 slices starting at baseArrayLayer=1 -> 3 dispatches, 0 barriers
       *    - Overlapping partial rects on same (level, layer) -> 1 barrier */
      struct hk_image arr = {0};
      vk_object_base_init(&dev->vk, &arr.vk.base, VK_OBJECT_TYPE_IMAGE);
      arr.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      arr.vk.image_type = VK_IMAGE_TYPE_2D;
      arr.vk.extent = (VkExtent3D){ 64, 64, 1 };
      arr.vk.mip_levels = 2;
      arr.vk.array_layers = 4;
      arr.vk.samples = VK_SAMPLE_COUNT_1_BIT;
      arr.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      arr.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      arr.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      arr.vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      arr.plane_count = 1;
      arr.planes[0].addr = UINT64_C(0x200000000);
      arr.planes[0].layout = (struct ail_layout){
         .width_px = 64,
         .height_px = 64,
         .depth_px = 4,
         .levels = 2,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .renderable = true,
         .policy = policy,
         .g18g = agx_chip_is_agx3d(chip),
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      ail_make_miptree(&arr.planes[0].layout);

      const VkBufferImageCopy2 b2i_arr_reg = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 3 },
         .imageOffset = { 4, 4, 0 },
         .imageExtent = { 32, 32, 1 },
      };
      const VkCopyBufferToImageInfo2 b2i_arr = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&buf),
         .dstImage = hk_image_to_handle(&arr),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &b2i_arr_reg,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_arr);
      assert(cmd->vk.record_result == VK_SUCCESS);
      if (gen10) {
         assert(vk_meta_copy_buf2img_gfx_calls == 0);
         assert(agx2_compute_dispatches == 3);
         assert(stub_pipeline_barrier_calls == 0);
         assert(last_meta_key_equals("hk-agx3-compressed-buf2img-layout"));
      } else {
         assert(!last_meta_key_equals("hk-agx3-compressed-buf2img-layout"));
      }

      if (gen10) {
         const VkBufferImageCopy2 b2i_overlap[2] = {
            {
               .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
               .bufferOffset = 0,
               .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1 },
               .imageOffset = { 0, 0, 0 },
               .imageExtent = { 24, 16, 1 },
            },
            {
               .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
               .bufferOffset = 24 * 16 * 4,
               .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1 },
               .imageOffset = { 24, 0, 0 },
               .imageExtent = { 24, 16, 1 },
            },
         };
         const VkCopyBufferToImageInfo2 b2i_ov = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
            .srcBuffer = hk_buffer_to_handle(&buf),
            .dstImage = hk_image_to_handle(&arr),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 2,
            .pRegions = b2i_overlap,
         };
         reset_counters();
         init_cmd(cmd, pool, dev);
         hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_ov);
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(vk_meta_copy_buf2img_gfx_calls == 0);
         assert(agx2_compute_dispatches == 2);
         assert(stub_pipeline_barrier_calls == 1);
         assert(last_meta_key_equals("hk-agx3-compressed-buf2img-layout"));

         /* Single-level 3D compressed BufferToImage upload: 3 slices at z=1. */
         struct hk_image vol = arr;
         vol.vk.image_type = VK_IMAGE_TYPE_3D;
         vol.vk.extent = (VkExtent3D){ 64, 64, 4 };
         vol.vk.mip_levels = 1;
         vol.vk.array_layers = 1;
         vol.planes[0].addr = UINT64_C(0x240000000);
         vol.planes[0].layout = (struct ail_layout){
            .width_px = 64,
            .height_px = 64,
            .depth_px = 4,
            .levels = 1,
            .sample_count_sa = 1,
            .tiling = AIL_TILING_GPU,
            .compressed = true,
            .renderable = true,
            .mipmapped_z = true,
            .policy = policy,
            .g18g = agx_chip_is_agx3d(chip),
            .format = PIPE_FORMAT_R16G16B16A16_FLOAT,
         };
         vol.vk.format = VK_FORMAT_R16G16B16A16_SFLOAT;
         ail_make_miptree(&vol.planes[0].layout);

         const VkBufferImageCopy2 b2i_vol_reg = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageOffset = { 0, 0, 1 },
            .imageExtent = { 64, 64, 3 },
         };
         const VkCopyBufferToImageInfo2 b2i_vol = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
            .srcBuffer = hk_buffer_to_handle(&buf),
            .dstImage = hk_image_to_handle(&vol),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &b2i_vol_reg,
         };
         reset_counters();
         init_cmd(cmd, pool, dev);
         hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_vol);
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(vk_meta_copy_buf2img_gfx_calls == 0);
         assert(agx2_compute_dispatches == 3);
         assert(stub_pipeline_barrier_calls == 0);
         assert(last_meta_key_equals("hk-agx3-compressed-buf2img-layout"));

         /* 2. Layered compressed 1:1 RGBA8/BGRA8 blit on Gen10:
          *    - ALIAS_BIT with disjoint VAs admitted across 2 layers
          *    - Multi-region same (level, layer) executes cleanly on compute
          *      (uses CDM visibility flush + split rather than CmdPipelineBarrier2)
          *    - has_va_alias == 1 and overlapping VAs fail closed to gfx */
         struct hk_image arr_dst = arr;
         arr_dst.vk.format = VK_FORMAT_B8G8R8A8_UNORM;
         arr_dst.planes[0].addr = UINT64_C(0x280000000);
         arr_dst.planes[0].layout.format = PIPE_FORMAT_B8G8R8A8_UNORM;

         const VkImageBlit2 blit_1to1 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 2 },
            .srcOffsets = { { 0, 0, 0 }, { 64, 64, 1 } },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 2 },
            .dstOffsets = { { 0, 0, 0 }, { 64, 64, 1 } },
         };
         const VkBlitImageInfo2 blit_info = {
            .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
            .srcImage = hk_image_to_handle(&arr),
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = hk_image_to_handle(&arr_dst),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &blit_1to1,
            .filter = VK_FILTER_NEAREST,
         };
         reset_counters();
         init_cmd(cmd, pool, dev);
         hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &blit_info);
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(vk_meta_blit_calls == 0);
         assert(agx2_compute_dispatches == 2);

         const VkImageBlit2 blit_same_layer[2] = {
            {
               .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
               .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
               .srcOffsets = { { 0, 0, 0 }, { 32, 64, 1 } },
               .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1 },
               .dstOffsets = { { 0, 0, 0 }, { 32, 64, 1 } },
            },
            {
               .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
               .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1 },
               .srcOffsets = { { 32, 0, 0 }, { 64, 64, 1 } },
               .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1 },
               .dstOffsets = { { 32, 0, 0 }, { 64, 64, 1 } },
            },
         };
         const VkBlitImageInfo2 blit_ov = {
            .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
            .srcImage = hk_image_to_handle(&arr),
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = hk_image_to_handle(&arr_dst),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 2,
            .pRegions = blit_same_layer,
            .filter = VK_FILTER_NEAREST,
         };
         reset_counters();
         init_cmd(cmd, pool, dev);
         hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &blit_ov);
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(vk_meta_blit_calls == 0);
         assert(agx2_compute_dispatches == 2);

         arr_dst.has_va_alias = 1;
         reset_counters();
         init_cmd(cmd, pool, dev);
         hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &blit_info);
         assert(vk_meta_blit_calls == 1);
         assert(agx2_compute_dispatches == 0);
         arr_dst.has_va_alias = 0;

         arr_dst.planes[0].addr = arr.planes[0].addr;
         reset_counters();
         init_cmd(cmd, pool, dev);
         hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &blit_info);
         assert(vk_meta_blit_calls == 1);
         assert(agx2_compute_dispatches == 0);
      }

      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&arr.vk.base);
      vk_object_base_finish(&buf.vk.base);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }
}

/* Large compressed colour copies stay on the native tile pass for formats
 * without a compute block-copy encoding (such as R10G10B10A2), move to the
 * compute block-copy path on native AGX3B (G15G / G16G / G17P), and keep raw
 * 128-bit copies where too small or not eligible for compressed copy. */
static void
test_large_compressed_copy_uses_tile_pass(void)
{
   const VkQueueFlags gfx_queue =
      VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
   const VkQueueFlags async_queue =
      VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
   const VkFormat rgba8 = VK_FORMAT_R8G8B8A8_UNORM;
   const VkFormat srgba8 = VK_FORMAT_R8G8B8A8_SRGB;
   const VkFormat rgba16f = VK_FORMAT_R16G16B16A16_SFLOAT;
   const VkFormat rgb10a2 = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
   const VkFormat r11g11b10f = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
   const VkFormat r8 = VK_FORMAT_R8_UNORM;
   const VkFormat rg8 = VK_FORMAT_R8G8_UNORM;
   const VkFormat rgba32f = VK_FORMAT_R32G32B32A32_SFLOAT;
   const struct {
      enum agx_chip chip;
      VkFormat src, dst;
      uint32_t w, h, levels, layers, regions;
      bool compressed;
      VkQueueFlags queue;
      unsigned tile_passes;
      bool block_copy;
      VkFormat view;
      /* The raw copy skips the unused bytes of solid tiles. */
      bool solid;
      VkImageUsageFlags usage;
      VkSampleCountFlagBits samples;
      uint32_t perftest;
      /* Another path copies it. Only the solid tile kernel is ruled out. */
      bool other;
   } cases[] = {
      /* Native AGX3B (G15G / G16G / G17P) uses the compute block-copy path. */
      { AGX_CHIP_G16G, rgba8, rgba8, 1920, 1080, 1, 1, 1, true,
        gfx_queue, 0, true, VK_FORMAT_UNDEFINED },
      { AGX_CHIP_G15G, rgba8, rgba8, 1920, 1080, 1, 1, 1, true,
        gfx_queue, 0, true, VK_FORMAT_UNDEFINED },
      { AGX_CHIP_G17P, rgba8, rgba8, 1920, 1080, 1, 1, 1, true,
        gfx_queue, 0, true, VK_FORMAT_UNDEFINED },
      { AGX_CHIP_G16G, rgba8, srgba8, 1920, 1080, 1, 1, 1, true,
        gfx_queue, 0, true, VK_FORMAT_UNDEFINED },
      { AGX_CHIP_G16G, rgba16f, rgba16f, 1920, 1080, 1, 1, 1, true,
        gfx_queue, 0, true, VK_FORMAT_UNDEFINED },
      { AGX_CHIP_G16G, rgb10a2, rgb10a2, 1920, 1080, 1, 1, 1, true,
        gfx_queue, 1, false, VK_FORMAT_A2B10G10R10_UINT_PACK32 },

      /* No integer view of the compression class: NaNs would change. */
      { AGX_CHIP_G16G, r11g11b10f, r11g11b10f, 1920, 1080, 1, 1, 1, true,
        gfx_queue, 0, false, .solid = true },
      /* Too small to pay for a render. */
      { AGX_CHIP_G16G, rgba8, rgba8, 512, 512, 1, 1, 1, true,
        gfx_queue, 0, false, .solid = true },
      /* Nothing to save without compression. */
      { AGX_CHIP_G16G, rgba8, rgba8, 1920, 1080, 1, 1, 1, false,
        gfx_queue, 0, false },
      /* A compute queue does not get a render. */
      {AGX_CHIP_G16G, rgba8, rgba8, 1920, 1080, 1, 1, 1, true, async_queue, 0,
       .solid = true},
      {AGX_CHIP_G15G, rgba8, rgba8, 1920, 1080, 1, 1, 1, true, async_queue, 0,
       .solid = true},
      {AGX_CHIP_G17P, rgba8, rgba8, 1920, 1080, 1, 1, 1, true, async_queue, 0,
       .solid = true},
      /* Solid tiles of 2, 8 and 16 B/px. 1 B/px takes the raw copy. */
      {AGX_CHIP_G16G, r8, r8, 1920, 1080, 1, 1, 1, true, async_queue, 0},
      {AGX_CHIP_G16G, rg8, rg8, 1920, 1080, 1, 1, 1, true, async_queue, 0,
       .solid = true},
      {AGX_CHIP_G16G, rgba16f, rgba16f, 1920, 1080, 1, 1, 1, true, async_queue,
       0, .solid = true},
      {AGX_CHIP_G16G, rgba32f, rgba32f, 1920, 1080, 1, 1, 1, true, async_queue,
       0, .solid = true},
      {AGX_CHIP_G16G, rgba8, rgba8, 1920, 1080, 1, 1, 1, true, async_queue, 0,
       .solid = true, .perftest = HK_PERF_FULLCDMBARRIER},
      /* Raw metadata writes are not safe: storage usage and multisampling. */
      {AGX_CHIP_G16G, rgba8, rgba8, 512, 512, 1, 1, 1, true, gfx_queue, 0,
       true, .usage = VK_IMAGE_USAGE_STORAGE_BIT},
      {AGX_CHIP_G16G, rgba8, rgba8, 512, 512, 1, 1, 1, true, gfx_queue, 1,
       .view = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_4_BIT},
      /* Raw metadata writes leave stale metadata. */
      {AGX_CHIP_G17S, rgba8, rgba8, 1920, 1080, 1, 1, 1, true, async_queue, 0,
       .other = true},
      /* Less than 1 MiB. */
      {AGX_CHIP_G16G, rgba8, rgba8, 256, 256, 1, 1, 1, true, async_queue, 0,
       .other = true},
      /* More than one render: layers, levels. */
      { AGX_CHIP_G16G, rgba8, rgba8, 1920, 1080, 1, 2, 1, true,
        gfx_queue, 0, false },
      { AGX_CHIP_G16G, rgba8, rgba8, 2048, 2048, 2, 1, 2, true,
        gfx_queue, 0, false },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = cases[i].chip;
      pdev->dev.params.num_clusters_total = 1;
      pdev->vk.properties.maxImageDimension3D = 2048;
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
      pdev->queue_families[0].queue_flags = cases[i].queue;
      pdev->queue_families[0].queue_count = 1;
      pdev->queue_family_count = 1;

      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->dev = pdev->dev;
      dev->perftest = cases[i].perftest;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      const VkSampleCountFlagBits samples =
         cases[i].samples ? cases[i].samples : VK_SAMPLE_COUNT_1_BIT;
      struct hk_image src = {0}, dst = {0};
      struct hk_image *imgs[2] = { &src, &dst };
      for (unsigned j = 0; j < 2; ++j) {
         const VkFormat format = j ? cases[i].dst : cases[i].src;
         imgs[j]->vk.base.type = VK_OBJECT_TYPE_IMAGE;
         imgs[j]->vk.format = format;
         imgs[j]->vk.image_type = VK_IMAGE_TYPE_2D;
         imgs[j]->vk.extent = (VkExtent3D){ cases[i].w, cases[i].h, 1 };
         imgs[j]->vk.mip_levels = cases[i].levels;
         imgs[j]->vk.array_layers = cases[i].layers;
         imgs[j]->vk.samples = samples;
         imgs[j]->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         imgs[j]->vk.usage =
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            cases[i].usage;
         imgs[j]->plane_count = 1;
         imgs[j]->planes[0].layout = (struct ail_layout){
            .width_px = cases[i].w,
            .height_px = cases[i].h,
            .depth_px = cases[i].layers,
            .levels = cases[i].levels,
            .sample_count_sa = samples,
            .tiling = AIL_TILING_GPU,
            .compressed = cases[i].compressed,
            .format = hk_format_to_pipe_format(format),
         };
         ail_make_miptree(&imgs[j]->planes[0].layout);
         assert(imgs[j]->planes[0].layout.compressed == cases[i].compressed);
         imgs[j]->planes[0].addr = 0x40000000ull + (uint64_t)j * 0x10000000ull;
      }

      VkImageCopy2 regions[2];
      assert(cases[i].regions <= ARRAY_SIZE(regions));
      for (uint32_t r = 0; r < cases[i].regions; ++r) {
         const VkImageSubresourceLayers sub = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = r,
            .layerCount = cases[i].layers,
         };
         regions[r] = (VkImageCopy2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            .srcSubresource = sub,
            .dstSubresource = sub,
            .extent = { cases[i].w >> r, cases[i].h >> r, 1 },
         };
      }
      const VkCopyImageInfo2 copy_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&dst),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = cases[i].regions,
         .pRegions = regions,
      };

      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &copy_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(cases[i].other ||
             vk_meta_copy_image_gfx_calls == cases[i].tile_passes);
      if (cases[i].tile_passes) {
         assert(precomp_dispatches == 0 && agx2_compute_dispatches == 0);
         assert(last_copy_image_dst_props.color.view_format == cases[i].view);
      } else if (cases[i].block_copy) {
         assert(precomp_dispatches == 0 && agx2_compute_dispatches == 1);
         assert(last_meta_key_equals("hk-g17p-block-copy-image-layout"));
         assert(last_dispatch_groups[0] == DIV_ROUND_UP(cases[i].w, 32u));
         assert(last_dispatch_groups[1] == DIV_ROUND_UP(cases[i].h, 32u));
         assert(last_dispatch_groups[2] == 1);
      } else if (!cases[i].other) {
         /* The raw copy is stubbed: it counts a dispatch without a kernel. */
         assert(precomp_dispatches == 1 && agx2_compute_dispatches == 0);
         assert(precomp_launch_count == (cases[i].solid ? 1 : 0));
      }
      unsigned solid_launches = 0;
      for (unsigned l = 0; l < precomp_launch_count; ++l)
         solid_launches += precomp_launches[l].idx == LIBAGX_COPY_SOLID_TILES;
      assert(solid_launches == cases[i].solid);
      if (cases[i].solid) {
         const struct ail_layout *layout = &src.planes[0].layout;
         const struct libagx_copy_solid_tiles_args *a = &last_copy_solid_args;
         /* Eight pixels an item. */
         assert(a->uint4s_per_item * 16 ==
                8 * util_format_get_blocksize(layout->format));
         assert(a->solid_mode == (uint32_t)ail_tile_mode_solid(layout->format));
         assert(a->width_tl == DIV_ROUND_UP(cases[i].w, 16));
         assert(a->height_tl == DIV_ROUND_UP(cases[i].h, 16));
         assert(a->src_body == src.planes[0].addr);
         assert(a->dst_body == dst.planes[0].addr);
         assert(a->src_meta == src.planes[0].addr + layout->metadata_offset_B);
         assert(a->dst_meta == dst.planes[0].addr + layout->metadata_offset_B);
         assert(precomp_launches[0].idx == LIBAGX_COPY_SOLID_TILES);
         assert(precomp_launches[0].barrier ==
                (cases[i].perftest ? AGX_BARRIER_ALL : AGX_BARRIER_OVERLAP));
      }

      if (cases[i].solid && !cases[i].perftest) {
         struct hk_image third = src, fourth = dst;
         third.planes[0].addr = 0x60000000ull;
         fourth.planes[0].addr = 0x70000000ull;
         vk_object_base_finish(&cmd->vk.base);

         for (unsigned dependent = 0; dependent < 2; ++dependent) {
            uint8_t stream[8];
            struct hk_cs cs = {
               .cmd = cmd,
               .type = HK_CS_CDM,
               .current = stream,
            };
            hk_drm_attachment_set_init(&cs.compute_attachments);
            reset_counters();
            init_cmd(cmd, pool, dev);
            cmd->current_cs.cs = &cs;
            simulate_cs_overlap = true;

            VkCopyImageInfo2 next = copy_info;
            next.srcImage = hk_image_to_handle(dependent ? &dst : &third);
            next.dstImage = hk_image_to_handle(&fourth);
            hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &copy_info);
            hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &next);

            assert(cmd->vk.record_result == VK_SUCCESS);
            assert(precomp_launch_count == 2);
            assert(precomp_launches[0].idx == LIBAGX_COPY_SOLID_TILES);
            assert(precomp_launches[1].idx == LIBAGX_COPY_SOLID_TILES);
            assert(!precomp_launches[0].overlap_was_open);
            assert(precomp_launches[1].overlap_was_open == !dependent);
            simulate_cs_overlap = false;
            cmd->current_cs.cs = NULL;
            if (!dependent)
               vk_object_base_finish(&cmd->vk.base);
         }
      }

      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }
}

static void
test_explicit_barriers_blit_and_resolve(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = chips[c];
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 0x7fffffff;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;

      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->dev = pdev->dev;
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->vk.dispatch_table.CmdPipelineBarrier2 = stub_cmd_pipeline_barrier2;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      /* Uncompressed 3-mip, 3-layer R8G8B8A8_UNORM image for even blit +
       * RAW mip-chain conflict test (Sites #1 & #2). */
      struct hk_image mip_img = {0};
      mip_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      mip_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      mip_img.vk.image_type = VK_IMAGE_TYPE_2D;
      mip_img.vk.extent = (VkExtent3D){64, 64, 1};
      mip_img.vk.mip_levels = 3;
      mip_img.vk.array_layers = 3;
      mip_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
      mip_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      mip_img.plane_count = 1;
      mip_img.planes[0].addr = UINT64_C(0x100000000);
      mip_img.planes[0].layout = (struct ail_layout){
         .width_px = 64,
         .height_px = 64,
         .depth_px = 3,
         .levels = 3,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      ail_make_miptree(&mip_img.planes[0].layout);

      /* Odd-dimension 2-layer image for libagx_mipmap_unorm8x4_odd (Site #1). */
      struct hk_image odd_img = mip_img;
      odd_img.vk.extent = (VkExtent3D){33, 33, 1};
      odd_img.vk.mip_levels = 2;
      odd_img.vk.array_layers = 2;
      odd_img.planes[0].addr = UINT64_C(0x200000000);
      odd_img.planes[0].layout = (struct ail_layout){
         .width_px = 33,
         .height_px = 33,
         .depth_px = 2,
         .levels = 2,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      ail_make_miptree(&odd_img.planes[0].layout);

      /* 4x MSAA -> 1x tiled & 2x MSAA -> 1x linear images for Site #3. */
      struct hk_image msaa_src = mip_img;
      msaa_src.vk.mip_levels = 1;
      msaa_src.vk.array_layers = 3;
      msaa_src.vk.samples = VK_SAMPLE_COUNT_4_BIT;
      msaa_src.planes[0].addr = UINT64_C(0x300000000);
      msaa_src.planes[0].layout = (struct ail_layout){
         .width_px = 64,
         .height_px = 64,
         .depth_px = 3,
         .levels = 1,
         .sample_count_sa = 4,
         .tiling = AIL_TILING_GPU,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      ail_make_miptree(&msaa_src.planes[0].layout);

      struct hk_image resolve_dst = mip_img;
      resolve_dst.vk.mip_levels = 1;
      resolve_dst.vk.array_layers = 3;
      resolve_dst.planes[0].addr = UINT64_C(0x400000000);
      resolve_dst.planes[0].layout = (struct ail_layout){
         .width_px = 64,
         .height_px = 64,
         .depth_px = 3,
         .levels = 1,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      ail_make_miptree(&resolve_dst.planes[0].layout);

      uint8_t upload_buf[4096];
      uint8_t fake_stream[256];
      struct hk_cs fake_cs = {0};

      /* 1. Multi-layer even mip blit + RAW mip0->mip1->mip2 conflict inside
       *    one BlitImage2 call. */
      const VkImageBlit2 even_regions[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 3},
            .srcOffsets = {{0, 0, 0}, {64, 64, 1}},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 3},
            .dstOffsets = {{0, 0, 0}, {32, 32, 1}},
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1},
            .srcOffsets = {{0, 0, 0}, {32, 32, 1}},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 2, 0, 1},
            .dstOffsets = {{0, 0, 0}, {16, 16, 1}},
         },
      };
      const VkBlitImageInfo2 even_blit = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&mip_img),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstImage = hk_image_to_handle(&mip_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 2,
         .pRegions = even_regions,
         .filter = VK_FILTER_LINEAR,
      };

      reset_counters();
      init_cmd(cmd, pool, dev);
      memset(&fake_cs, 0, sizeof(fake_cs));
      fake_cs.cmd = cmd;
      fake_cs.type = HK_CS_CDM;
      fake_cs.start = fake_stream;
      fake_cs.current = fake_stream;
      fake_cs.end = fake_stream + sizeof(fake_stream);
      hk_drm_attachment_set_init(&fake_cs.compute_attachments);
      cmd->current_cs.cs = &fake_cs;
      simulate_cs_overlap = true;

      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &even_blit);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(!cmd->state.xfer_global_store_recording);
      assert(precomp_launch_count == 4);
      for (unsigned i = 0; i < 4; ++i) {
         assert(precomp_launches[i].idx == LIBAGX_MIPMAP_UNORM8X4);
         assert(precomp_launches[i].barrier == AGX_BARRIER_OVERLAP);
         assert(precomp_launches[i].xfer_global_store);
      }
      /* Disjoint layers 1 and 2 keep overlap open; mip 1->2 reads mip 1 written
       * by layer 0 and MUST clear overlap_precomp_end before dispatching. */
      assert(!precomp_launches[0].overlap_was_open);
      assert(precomp_launches[1].overlap_was_open);
      assert(precomp_launches[2].overlap_was_open);
      assert(!precomp_launches[3].overlap_was_open);

      /* 2. Odd mip blit across 2 disjoint layers (Site #1). */
      const VkImageBlit2 odd_region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
         .srcOffsets = {{0, 0, 0}, {33, 33, 1}},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 2},
         .dstOffsets = {{0, 0, 0}, {16, 16, 1}},
      };
      const VkBlitImageInfo2 odd_blit = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&odd_img),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstImage = hk_image_to_handle(&odd_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &odd_region,
         .filter = VK_FILTER_LINEAR,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      cmd->uploader.main = (struct hk_uploader){
         .map = upload_buf,
         .base = UINT64_C(0x7000000000),
         .capacity = sizeof(upload_buf),
      };
      memset(&fake_cs, 0, sizeof(fake_cs));
      fake_cs.cmd = cmd;
      fake_cs.type = HK_CS_CDM;
      fake_cs.start = fake_stream;
      fake_cs.current = fake_stream;
      fake_cs.end = fake_stream + sizeof(fake_stream);
      hk_drm_attachment_set_init(&fake_cs.compute_attachments);
      cmd->current_cs.cs = &fake_cs;

      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &odd_blit);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(!cmd->state.xfer_global_store_recording);
      assert(precomp_launch_count == 2);
      assert(precomp_launches[0].idx == LIBAGX_MIPMAP_UNORM8X4_ODD);
      assert(precomp_launches[0].barrier == AGX_BARRIER_OVERLAP);
      assert(precomp_launches[0].xfer_global_store);
      assert(precomp_launches[1].idx == LIBAGX_MIPMAP_UNORM8X4_ODD);
      assert(precomp_launches[1].barrier == AGX_BARRIER_OVERLAP);
      assert(precomp_launches[1].xfer_global_store);
      assert(precomp_launches[1].overlap_was_open);

      /* 3. Multi-layer resolve (Site #3). */
      const VkImageResolve2 res_region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 3},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 3},
         .extent = {64, 64, 1},
      };
      const VkResolveImageInfo2 resolve_info = {
         .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&msaa_src),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstImage = hk_image_to_handle(&resolve_dst),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &res_region,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      memset(&fake_cs, 0, sizeof(fake_cs));
      fake_cs.cmd = cmd;
      fake_cs.type = HK_CS_CDM;
      fake_cs.start = fake_stream;
      fake_cs.current = fake_stream;
      fake_cs.end = fake_stream + sizeof(fake_stream);
      hk_drm_attachment_set_init(&fake_cs.compute_attachments);
      cmd->current_cs.cs = &fake_cs;

      hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &resolve_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(!cmd->state.xfer_global_store_recording);
      assert(precomp_launch_count == 3);
      for (unsigned i = 0; i < 3; ++i) {
         assert(precomp_launches[i].idx == LIBAGX_RESOLVE_UNORM8X4);
         assert(precomp_launches[i].barrier == AGX_BARRIER_OVERLAP);
         assert(precomp_launches[i].xfer_global_store);
         assert(precomp_launches[i].overlap_was_open == (i > 0));
      }

      /* 4. HK_PERF_FULLCDMBARRIER restores AGX_BARRIER_ALL on all 3 sites. */
      dev->perftest = HK_PERF_FULLCDMBARRIER;
      reset_counters();
      init_cmd(cmd, pool, dev);
      cmd->uploader.main = (struct hk_uploader){
         .map = upload_buf,
         .base = UINT64_C(0x7000000000),
         .capacity = sizeof(upload_buf),
      };
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &even_blit);
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &odd_blit);
      hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &resolve_info);
      assert(precomp_launch_count == 9);
      for (unsigned i = 0; i < 9; ++i)
         assert(precomp_launches[i].barrier == AGX_BARRIER_ALL);

      simulate_cs_overlap = false;
      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }
}

static void
test_explicit_barriers_agx2_copy_and_fill(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = chips[c];
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      struct hk_buffer buf_a = {0}, buf_b = {0}, buf_c = {0}, buf_d = {0};
      vk_object_base_init(&dev->vk, &buf_a.vk.base, VK_OBJECT_TYPE_BUFFER);
      vk_object_base_init(&dev->vk, &buf_b.vk.base, VK_OBJECT_TYPE_BUFFER);
      vk_object_base_init(&dev->vk, &buf_c.vk.base, VK_OBJECT_TYPE_BUFFER);
      vk_object_base_init(&dev->vk, &buf_d.vk.base, VK_OBJECT_TYPE_BUFFER);
      buf_a.vk.size = 4096;
      buf_a.vk.device_address = UINT64_C(0x10000000);
      buf_b.vk.size = 4096;
      buf_b.vk.device_address = UINT64_C(0x20000000);
      buf_c.vk.size = 4096;
      buf_c.vk.device_address = UINT64_C(0x30000000);
      buf_d.vk.size = 4096;
      buf_d.vk.device_address = UINT64_C(0x40000000);

      struct hk_cs fake_cs = {0};
      reset_counters();
      init_cmd(cmd, pool, dev);
      fake_cs.cmd = cmd;
      fake_cs.type = HK_CS_CDM;
      hk_drm_attachment_set_init(&fake_cs.compute_attachments);
      cmd->current_cs.cs = &fake_cs;
      simulate_cs_overlap = true;

      /* Sites #4, #5, #6: copy_uint4 + copy_uint (20B @ 16B), copy_uint +
       * copy_uchar (7B @ +4B), plus overlapping RAW copy (B -> C). */
      const VkBufferCopy2 r1 = {.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                                .srcOffset = 0,
                                .dstOffset = 0,
                                .size = 20};
      const VkCopyBufferInfo2 copy_ab = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&buf_a),
         .dstBuffer = hk_buffer_to_handle(&buf_b),
         .regionCount = 1,
         .pRegions = &r1,
      };
      hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(cmd), &copy_ab);

      const VkBufferCopy2 r2 = {.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                                .srcOffset = 260,
                                .dstOffset = 260,
                                .size = 7};
      const VkCopyBufferInfo2 copy_cd = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&buf_c),
         .dstBuffer = hk_buffer_to_handle(&buf_d),
         .regionCount = 1,
         .pRegions = &r2,
      };
      hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(cmd), &copy_cd);

      const VkBufferCopy2 r3 = {.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                                .srcOffset = 0,
                                .dstOffset = 0,
                                .size = 21};
      const VkCopyBufferInfo2 copy_bc = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&buf_b),
         .dstBuffer = hk_buffer_to_handle(&buf_c),
         .regionCount = 1,
         .pRegions = &r3,
      };
      hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(cmd), &copy_bc);

      assert(!cmd->state.xfer_global_store_recording);
      assert(precomp_launch_count == 6);
      assert(precomp_launches[0].idx == LIBAGX_COPY_UINT4);
      assert(precomp_launches[1].idx == LIBAGX_COPY_UINT);
      assert(precomp_launches[2].idx == LIBAGX_COPY_UINT);
      assert(precomp_launches[3].idx == LIBAGX_COPY_UCHAR);
      assert(precomp_launches[4].idx == LIBAGX_COPY_UINT4);
      assert(precomp_launches[5].idx == LIBAGX_COPY_UCHAR);
      for (unsigned i = 0; i < 6; ++i) {
         assert(precomp_launches[i].barrier == AGX_BARRIER_OVERLAP);
         assert(precomp_launches[i].xfer_global_store);
      }
      /* Disjoint segments & disjoint copy C->D do NOT arm an AGX2 barrier;
       * conflicting RAW copy B->C DOES arm cdm_barrier_pending on its first
       * segment, while its trailing uchar segment overlaps cleanly. */
      assert(!precomp_launches[0].agx2_barrier_was_pending);
      assert(!precomp_launches[1].agx2_barrier_was_pending);
      assert(!precomp_launches[2].agx2_barrier_was_pending);
      assert(!precomp_launches[3].agx2_barrier_was_pending);
      assert(precomp_launches[4].agx2_barrier_was_pending);
      assert(!precomp_launches[5].agx2_barrier_was_pending);

      /* Sites #9 & #10: aligned fill_uint4, 4B-aligned fill, plus RAW copy
       * reading the filled buffer, plus UpdateBuffer (>256B -> hk_cmd_copy). */
      reset_counters();
      init_cmd(cmd, pool, dev);
      memset(&fake_cs, 0, sizeof(fake_cs));
      fake_cs.cmd = cmd;
      fake_cs.type = HK_CS_CDM;
      hk_drm_attachment_set_init(&fake_cs.compute_attachments);
      cmd->current_cs.cs = &fake_cs;

      hk_CmdFillBuffer(hk_cmd_buffer_to_handle(cmd), hk_buffer_to_handle(&buf_a),
                       0, 64, 0x12345678u);
      hk_CmdFillBuffer(hk_cmd_buffer_to_handle(cmd), hk_buffer_to_handle(&buf_b),
                       4, 12, 0xdeadbeefu);
      hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(cmd), &copy_ab);
      uint8_t update_data[512] = {0};
      hk_CmdUpdateBuffer(hk_cmd_buffer_to_handle(cmd),
                         hk_buffer_to_handle(&buf_d), 0, sizeof(update_data),
                         update_data);

      assert(!cmd->state.xfer_global_store_recording);
      assert(precomp_launch_count == 5);
      assert(precomp_launches[0].idx == LIBAGX_FILL_UINT4);
      assert(precomp_launches[1].idx == LIBAGX_FILL);
      assert(precomp_launches[2].idx == LIBAGX_COPY_UINT4);
      assert(precomp_launches[3].idx == LIBAGX_COPY_UINT);
      assert(precomp_launches[4].idx == LIBAGX_COPY_UINT4);
      for (unsigned i = 0; i < 5; ++i) {
         assert(precomp_launches[i].barrier == AGX_BARRIER_OVERLAP);
         assert(precomp_launches[i].xfer_global_store);
      }
      assert(!precomp_launches[0].agx2_barrier_was_pending);
      assert(!precomp_launches[1].agx2_barrier_was_pending);
      assert(precomp_launches[2].agx2_barrier_was_pending);
      assert(!precomp_launches[3].agx2_barrier_was_pending);
      assert(!precomp_launches[4].agx2_barrier_was_pending);

      /* FULLCDMBARRIER restores AGX_BARRIER_ALL across all 5 AGX2 sites. */
      dev->perftest = HK_PERF_FULLCDMBARRIER;
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(cmd), &copy_ab);
      hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(cmd), &copy_cd);
      hk_CmdFillBuffer(hk_cmd_buffer_to_handle(cmd), hk_buffer_to_handle(&buf_a),
                       0, 64, 0x1u);
      hk_CmdFillBuffer(hk_cmd_buffer_to_handle(cmd), hk_buffer_to_handle(&buf_b),
                       4, 12, 0x2u);
      assert(precomp_launch_count == 6);
      for (unsigned i = 0; i < 6; ++i)
         assert(precomp_launches[i].barrier == AGX_BARRIER_ALL);

      simulate_cs_overlap = false;
      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&buf_a.vk.base);
      vk_object_base_finish(&buf_b.vk.base);
      vk_object_base_finish(&buf_c.vk.base);
      vk_object_base_finish(&buf_d.vk.base);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }
}

static void
test_explicit_barriers_r11_compressed_copies(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G17S,
      AGX_CHIP_G17D,
      AGX_CHIP_G18G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      const enum agx_barrier expected_partial =
         agx_chip_cdm_pure_ssbo_weak(chip) ? AGX_BARRIER_NONE : AGX_BARRIER_ALL;

      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = chip;
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 0x7fffffff;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;

      struct agx_va sampler_va = {.addr = UINT64_C(0x90000000)};
      struct agx_bo sampler_bo = {.va = &sampler_va};
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->dev = pdev->dev;
      dev->samplers.table.bo = &sampler_bo;
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->vk.dispatch_table.CmdPipelineBarrier2 = stub_cmd_pipeline_barrier2;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      struct hk_image dst_img = {0};
      dst_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      dst_img.vk.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
      dst_img.vk.image_type = VK_IMAGE_TYPE_2D;
      dst_img.vk.extent = (VkExtent3D){128, 128, 1};
      dst_img.vk.mip_levels = 2;
      dst_img.vk.array_layers = 2;
      dst_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
      dst_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      dst_img.plane_count = 1;
      dst_img.planes[0].addr = UINT64_C(0x500000000);
      dst_img.planes[0].layout = (struct ail_layout){
         .width_px = 128,
         .height_px = 128,
         .depth_px = 2,
         .levels = 2,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_R11G11B10_FLOAT,
      };
      ail_make_miptree(&dst_img.planes[0].layout);
      assert(ail_is_level_logically_compressed(&dst_img.planes[0].layout, 0));
      assert(ail_is_level_logically_compressed(&dst_img.planes[0].layout, 1));

      /* Uncompressed R32_UINT source so hk_agx3_copy_identical_image declines
       * and hk_m5_copy_compressed_r11_image handles the copy directly. */
      struct hk_image src_img = dst_img;
      src_img.vk.format = VK_FORMAT_R32_UINT;
      src_img.planes[0].addr = UINT64_C(0x600000000);
      src_img.planes[0].layout = (struct ail_layout){
         .width_px = 128,
         .height_px = 128,
         .depth_px = 2,
         .levels = 2,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = false,
         .format = PIPE_FORMAT_R32_UINT,
      };
      ail_make_miptree(&src_img.planes[0].layout);

      struct hk_buffer buf = {0};
      vk_object_base_init(&dev->vk, &buf.vk.base, VK_OBJECT_TYPE_BUFFER);
      buf.vk.size = 1u << 20;
      buf.vk.device_address = UINT64_C(0x400000000);

      /* Site #7a: disjoint full-level multi-mip BufferToImage -> overlap reset,
       * zero intra-call pipeline barriers. */
      const VkBufferImageCopy2 b2i_full[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = 0,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {128, 128, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = 128 * 128 * 4,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1},
            .imageExtent = {64, 64, 1},
         },
      };
      const VkCopyBufferToImageInfo2 b2i_full_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&buf),
         .dstImage = hk_image_to_handle(&dst_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 2,
         .pRegions = b2i_full,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_full_info);
      hk_tiled_upload_pending_drain(cmd);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(stub_pipeline_barrier_calls == 0);
      const bool sampled_reset = agx_chip_raw_metadata_writes_stale(chip);
      unsigned reset_seen = 0;
      for (unsigned i = 0; i < precomp_launch_count; ++i) {
         const bool is_reset = sampled_reset
            ? precomp_launches[i].idx ==
                 LIBAGX_AGX3_RESET_COMPRESSION_METADATA(0, 0)
            : (precomp_launches[i].idx == LIBAGX_RESET_COMPRESSION_METADATA(0) ||
               precomp_launches[i].idx == LIBAGX_RESET_COMPRESSION_METADATA(1));
         if (is_reset) {
            assert(precomp_launches[i].barrier == AGX_BARRIER_OVERLAP);
            reset_seen++;
         }
      }
      assert(reset_seen == 2);
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);

      /* Site #7b: tile-aligned partial-level BufferToImage with two regions
       * touching the same (level=0, layer=0) -> tile-rect metadata RESET with
       * AGX_BARRIER_OVERLAP (zero full-tile decompress), plus intra-call
       * compute barrier between the two regions. */
      const VkBufferImageCopy2 b2i_aligned_partial[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = 0,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageOffset = {0, 0, 0},
            .imageExtent = {32, 32, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = 32 * 32 * 4,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageOffset = {32, 0, 0},
            .imageExtent = {32, 32, 1},
         },
      };
      const VkCopyBufferToImageInfo2 b2i_aligned_partial_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&buf),
         .dstImage = hk_image_to_handle(&dst_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 2,
         .pRegions = b2i_aligned_partial,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd),
                               &b2i_aligned_partial_info);
      hk_tiled_upload_pending_drain(cmd);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(stub_pipeline_barrier_calls == 1);
      reset_seen = 0;
      for (unsigned i = 0; i < precomp_launch_count; ++i) {
         const bool is_reset = sampled_reset
            ? precomp_launches[i].idx ==
                 LIBAGX_AGX3_RESET_COMPRESSION_METADATA(0, 0)
            : precomp_launches[i].idx == LIBAGX_RESET_COMPRESSION_METADATA(0);
         assert(precomp_launches[i].idx != LIBAGX_AGX3_DECOMPRESS(0, 0));
         if (is_reset) {
            assert(precomp_launches[i].barrier == AGX_BARRIER_OVERLAP);
            assert(precomp_launches[i].tile_x_off == (reset_seen == 0 ? 0 : 2));
            assert(precomp_launches[i].tile_y_off == 0);
            assert(precomp_launches[i].rect_w_tl == 2);
            assert(precomp_launches[i].rect_h_tl == 2);
            reset_seen++;
         }
      }
      assert(reset_seen == 2);
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);

      /* Site #7b2: unaligned partial-level BufferToImage with two regions
       * touching the same (level=0, layer=0) -> tile-rect decompress of ONLY
       * the touched 2x2 tiles with weak ordering on coherent single-die chips,
       * AGX_BARRIER_ALL on G17D/G18G, AND intra-call compute barrier emitted. */
      const VkBufferImageCopy2 b2i_partial[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = 0,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageOffset = {4, 4, 0},
            .imageExtent = {24, 24, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = 24 * 24 * 4,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageOffset = {36, 4, 0},
            .imageExtent = {24, 24, 1},
         },
      };
      const VkCopyBufferToImageInfo2 b2i_partial_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&buf),
         .dstImage = hk_image_to_handle(&dst_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 2,
         .pRegions = b2i_partial,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_partial_info);
      hk_tiled_upload_pending_drain(cmd);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(stub_pipeline_barrier_calls == 1);
      unsigned decomp_seen = 0;
      for (unsigned i = 0; i < precomp_launch_count; ++i) {
         if (precomp_launches[i].idx == LIBAGX_AGX3_DECOMPRESS(0, 0)) {
            assert(precomp_launches[i].barrier == expected_partial);
            assert(precomp_launches[i].tile_x_off ==
                   (decomp_seen == 0 ? 0 : 2));
            assert(precomp_launches[i].tile_y_off == 0);
            assert(precomp_launches[i].rect_w_tl == 2);
            assert(precomp_launches[i].rect_h_tl == 2);
            assert(precomp_launches[i].grid.count[0] == 2 * 32);
            assert(precomp_launches[i].grid.count[1] == 2);
            decomp_seen++;
         }
      }
      assert(decomp_seen == 2);
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);

      /* Site #7c: alias scope forces AGX_BARRIER_ALL on partial decompress. */
      p_atomic_set(&dev->alias_live, 1);
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_partial_info);
      hk_tiled_upload_pending_drain(cmd);
      assert(cmd->vk.record_result == VK_SUCCESS);
      decomp_seen = 0;
      for (unsigned i = 0; i < precomp_launch_count; ++i) {
         if (precomp_launches[i].idx == LIBAGX_AGX3_DECOMPRESS(0, 0)) {
            assert(precomp_launches[i].barrier == AGX_BARRIER_ALL);
            decomp_seen++;
         }
      }
      assert(decomp_seen == 2);
      p_atomic_set(&dev->alias_live, 0);
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);
      free(cmd->tiled_upload_regions);
      free(cmd->tiled_upload_attach);

      /* Site #8a: disjoint src != dst full-level multi-mip CopyImage2 ->
       * AGX_BARRIER_OVERLAP reset, meta_overlap=true, tile_quad dispatch,
       * zero intra-call barrier. */
      const VkImageCopy2 img_full[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .extent = {128, 128, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1},
            .extent = {64, 64, 1},
         },
      };
      const VkCopyImageInfo2 img_full_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src_img),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&dst_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 2,
         .pRegions = img_full,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &img_full_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(stub_pipeline_barrier_calls == 0);
      assert(agx2_compute_dispatches == 2);
      assert(compute_dispatches[0].groups[0] == 8 &&
             compute_dispatches[0].groups[1] == 8 &&
             compute_dispatches[0].groups[2] == 1);
      assert(compute_dispatches[1].groups[0] == 4 &&
             compute_dispatches[1].groups[1] == 4 &&
             compute_dispatches[1].groups[2] == 1);
      assert(last_dispatch_meta_overlap);
      assert(precomp_launch_count == 2);
      for (unsigned i = 0; i < 2; ++i) {
         if (sampled_reset) {
            assert(precomp_launches[i].idx ==
                   LIBAGX_AGX3_RESET_COMPRESSION_METADATA(0, 0));
         } else {
            assert(precomp_launches[i].idx == LIBAGX_RESET_COMPRESSION_METADATA(0) ||
                   precomp_launches[i].idx == LIBAGX_RESET_COMPRESSION_METADATA(1));
         }
         assert(precomp_launches[i].barrier == AGX_BARRIER_OVERLAP);
      }
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);

      /* Site #8b: disjoint src != dst unaligned partial-level 2-layer
       * CopyImage2 -> expected_partial on tile-rect decompress, single layered
       * 3D compute dispatch (gz == 2) with meta_overlap=true. */
      const VkImageCopy2 img_partial = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
         .srcOffset = {4, 4, 0},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
         .dstOffset = {4, 4, 0},
         .extent = {24, 24, 1},
      };
      const VkCopyImageInfo2 img_partial_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src_img),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&dst_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &img_partial,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &img_partial_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(agx2_compute_dispatches == 1);
      assert(last_dispatch_groups[0] == 3 && last_dispatch_groups[1] == 3 &&
             last_dispatch_groups[2] == 2);
      assert(last_dispatch_meta_overlap);
      assert(precomp_launch_count == 1);
      assert(precomp_launches[0].idx == LIBAGX_AGX3_DECOMPRESS(0, 1));
      assert(precomp_launches[0].barrier == expected_partial);
      assert(precomp_launches[0].tile_x_off == 0 &&
             precomp_launches[0].tile_y_off == 0 &&
             precomp_launches[0].rect_w_tl == 2 &&
             precomp_launches[0].rect_h_tl == 2 &&
             precomp_launches[0].grid.count[2] == 2);
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);

      /* Site #8b2: 16-aligned partial-level 2-layer CopyImage2 -> tile-rect
       * metadata RESET (zero decompress) + single tile_quad layered 3D
       * dispatch (2x2x2). */
      const VkImageCopy2 img_partial_aligned = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
         .extent = {32, 32, 1},
      };
      const VkCopyImageInfo2 img_partial_aligned_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src_img),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&dst_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &img_partial_aligned,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &img_partial_aligned_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(agx2_compute_dispatches == 1);
      assert(last_dispatch_groups[0] == 2 && last_dispatch_groups[1] == 2 &&
             last_dispatch_groups[2] == 2);
      assert(last_dispatch_meta_overlap);
      assert(precomp_launch_count == 1);
      if (sampled_reset) {
         assert(precomp_launches[0].idx ==
                LIBAGX_AGX3_RESET_COMPRESSION_METADATA(0, 1));
      } else {
         assert(precomp_launches[0].idx ==
                LIBAGX_RESET_COMPRESSION_METADATA(0));
      }
      assert(precomp_launches[0].barrier == AGX_BARRIER_OVERLAP);
      assert(precomp_launches[0].tile_x_off == 0 &&
             precomp_launches[0].tile_y_off == 0 &&
             precomp_launches[0].rect_w_tl == 2 &&
             precomp_launches[0].rect_h_tl == 2 &&
             precomp_launches[0].grid.count[2] == 2);
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);

      /* Site #8c: same-image same-level CopyImage2 -> MUST keep AGX_BARRIER_ALL
       * and meta_overlap == false, decompressing only the touched 4x4 dst
       * tile box at tile_x_off=4. */
      const VkImageCopy2 img_same_level = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffset = {0, 0, 0},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstOffset = {64, 0, 0},
         .extent = {64, 64, 1},
      };
      const VkCopyImageInfo2 img_same_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&dst_img),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstImage = hk_image_to_handle(&dst_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &img_same_level,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &img_same_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(agx2_compute_dispatches == 1);
      assert(last_dispatch_groups[0] == 4 && last_dispatch_groups[1] == 4 &&
             last_dispatch_groups[2] == 1);
      assert(!last_dispatch_meta_overlap);
      assert(precomp_launch_count == 1);
      assert(precomp_launches[0].idx == LIBAGX_AGX3_DECOMPRESS(0, 0));
      assert(precomp_launches[0].barrier == AGX_BARRIER_ALL);
      assert(precomp_launches[0].tile_x_off == 4 &&
             precomp_launches[0].tile_y_off == 0 &&
             precomp_launches[0].rect_w_tl == 4 &&
             precomp_launches[0].rect_h_tl == 4);
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);

      /* Site #8e: DRS partial sub-rect (1780x1156+0+0 into 3024x1964
       * compressed B10G11R11) -> 111x72 interior RESET + 112x1 bottom
       * DECOMPRESS + 1x72 right DECOMPRESS (184 tiles decompressed instead of
       * all 23,247) + 1 tile_quad copy dispatch (112x73x1). */
      struct hk_image src_drs = dst_img;
      src_drs.vk.extent = (VkExtent3D){1780, 1156, 1};
      src_drs.vk.mip_levels = 1;
      src_drs.vk.array_layers = 1;
      src_drs.planes[0].addr = UINT64_C(0x700000000);
      src_drs.planes[0].layout = (struct ail_layout){
         .width_px = 1780,
         .height_px = 1156,
         .depth_px = 1,
         .levels = 1,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_R11G11B10_FLOAT,
      };
      ail_make_miptree(&src_drs.planes[0].layout);
      struct hk_image dst_drs = src_drs;
      dst_drs.vk.extent = (VkExtent3D){3024, 1964, 1};
      dst_drs.planes[0].addr = UINT64_C(0x800000000);
      dst_drs.planes[0].layout = (struct ail_layout){
         .width_px = 3024,
         .height_px = 1964,
         .depth_px = 1,
         .levels = 1,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_R11G11B10_FLOAT,
      };
      ail_make_miptree(&dst_drs.planes[0].layout);
      const VkImageCopy2 drs_copy = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .extent = {1780, 1156, 1},
      };
      const VkCopyImageInfo2 drs_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src_drs),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&dst_drs),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &drs_copy,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &drs_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(precomp_launch_count == 3);
      if (sampled_reset) {
         assert(precomp_launches[0].idx ==
                LIBAGX_AGX3_RESET_COMPRESSION_METADATA(0, 0));
      } else {
         assert(precomp_launches[0].idx ==
                LIBAGX_RESET_COMPRESSION_METADATA(0));
      }
      assert(precomp_launches[0].barrier == AGX_BARRIER_OVERLAP);
      assert(precomp_launches[0].tile_x_off == 0 &&
             precomp_launches[0].tile_y_off == 0 &&
             precomp_launches[0].rect_w_tl == 111 &&
             precomp_launches[0].rect_h_tl == 72);
      assert(precomp_launches[1].idx == LIBAGX_AGX3_DECOMPRESS(0, 0));
      assert(precomp_launches[1].barrier == AGX_BARRIER_OVERLAP);
      assert(precomp_launches[1].tile_x_off == 0 &&
             precomp_launches[1].tile_y_off == 72 &&
             precomp_launches[1].rect_w_tl == 112 &&
             precomp_launches[1].rect_h_tl == 1);
      assert(precomp_launches[2].idx == LIBAGX_AGX3_DECOMPRESS(0, 0));
      assert(precomp_launches[2].barrier == expected_partial);
      assert(precomp_launches[2].tile_x_off == 111 &&
             precomp_launches[2].tile_y_off == 0 &&
             precomp_launches[2].rect_w_tl == 1 &&
             precomp_launches[2].rect_h_tl == 72);
      assert(agx2_compute_dispatches == 1);
      assert(last_dispatch_groups[0] == 112 && last_dispatch_groups[1] == 73 &&
             last_dispatch_groups[2] == 1);
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);

      /* Site #8f: unaligned rect with interior + all 4 partial edge strips
       * (dstOffset={4,4}, extent={40,40} -> touched [0..3)x[0..3), interior
       * [1..2)x[1..2) reset + 4 disjoint boundary strips, general 8x8 copy). */
      const VkImageCopy2 img_4edges = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffset = {4, 4, 0},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstOffset = {4, 4, 0},
         .extent = {40, 40, 1},
      };
      const VkCopyImageInfo2 img_4edges_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src_img),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&dst_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &img_4edges,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &img_4edges_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(precomp_launch_count == 5);
      assert(precomp_launches[0].tile_x_off == 1 &&
             precomp_launches[0].tile_y_off == 1 &&
             precomp_launches[0].rect_w_tl == 1 &&
             precomp_launches[0].rect_h_tl == 1 &&
             precomp_launches[0].barrier == AGX_BARRIER_OVERLAP);
      assert(precomp_launches[1].idx == LIBAGX_AGX3_DECOMPRESS(0, 0) &&
             precomp_launches[1].tile_x_off == 0 &&
             precomp_launches[1].tile_y_off == 0 &&
             precomp_launches[1].rect_w_tl == 3 &&
             precomp_launches[1].rect_h_tl == 1);
      assert(precomp_launches[2].idx == LIBAGX_AGX3_DECOMPRESS(0, 0) &&
             precomp_launches[2].tile_x_off == 0 &&
             precomp_launches[2].tile_y_off == 2 &&
             precomp_launches[2].rect_w_tl == 3 &&
             precomp_launches[2].rect_h_tl == 1);
      assert(precomp_launches[3].idx == LIBAGX_AGX3_DECOMPRESS(0, 0) &&
             precomp_launches[3].tile_x_off == 0 &&
             precomp_launches[3].tile_y_off == 1 &&
             precomp_launches[3].rect_w_tl == 1 &&
             precomp_launches[3].rect_h_tl == 1);
      assert(precomp_launches[4].idx == LIBAGX_AGX3_DECOMPRESS(0, 0) &&
             precomp_launches[4].tile_x_off == 2 &&
             precomp_launches[4].tile_y_off == 1 &&
             precomp_launches[4].rect_w_tl == 1 &&
             precomp_launches[4].rect_h_tl == 1 &&
             precomp_launches[4].barrier == expected_partial);
      assert(agx2_compute_dispatches == 1);
      assert(last_dispatch_groups[0] == 5 && last_dispatch_groups[1] == 5 &&
             last_dispatch_groups[2] == 1);
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);

      /* Site #8g: 64x64x6 7-mip compressed R11 cubemap copy -> 7 layered 3D
       * dispatches (gz == 6) instead of 42 per-face dispatches, with
       * tile_quad on mips 0..2 (>= 16x16) and general 8x8 on mips 3..6. */
      struct hk_image cube_src = dst_img;
      cube_src.vk.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
      cube_src.vk.extent = (VkExtent3D){64, 64, 1};
      cube_src.vk.mip_levels = 7;
      cube_src.vk.array_layers = 6;
      cube_src.planes[0].addr = UINT64_C(0x900000000);
      cube_src.planes[0].layout = (struct ail_layout){
         .width_px = 64,
         .height_px = 64,
         .depth_px = 6,
         .levels = 7,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_R11G11B10_FLOAT,
      };
      ail_make_miptree(&cube_src.planes[0].layout);
      struct hk_image cube_dst = cube_src;
      cube_dst.planes[0].addr = UINT64_C(0xa00000000);
      VkImageCopy2 cube_regions[7];
      for (unsigned m = 0; m < 7; ++m) {
         const uint32_t dim = 64u >> m;
         cube_regions[m] = (VkImageCopy2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 6},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 6},
            .extent = {dim, dim, 1},
         };
      }
      const VkCopyImageInfo2 cube_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&cube_src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&cube_dst),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 7,
         .pRegions = cube_regions,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &cube_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(agx2_compute_dispatches == 7);
      assert(precomp_launch_count == 3);
      for (unsigned m = 0; m < 3; ++m) {
         const uint32_t tl = (64u >> m) / 16u;
         assert(compute_dispatches[m].groups[0] == tl &&
                compute_dispatches[m].groups[1] == tl &&
                compute_dispatches[m].groups[2] == 6);
         assert(precomp_launches[m].rect_w_tl == tl &&
                precomp_launches[m].rect_h_tl == tl &&
                precomp_launches[m].grid.count[2] == 6 &&
                precomp_launches[m].barrier == AGX_BARRIER_OVERLAP);
      }
      for (unsigned m = 3; m < 7; ++m) {
         assert(compute_dispatches[m].groups[0] == 1 &&
                compute_dispatches[m].groups[1] == 1 &&
                compute_dispatches[m].groups[2] == 6);
      }
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);

      /* Site #8i: multi-layer CopyImageToBuffer2 on 64x64x6 compressed R11 ->
       * single layered 3D dispatch (8x8x6). */
      const VkBufferImageCopy2 i2b_cube = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .bufferOffset = 0,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 6},
         .imageExtent = {64, 64, 1},
      };
      const VkCopyImageToBufferInfo2 i2b_cube_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
         .srcImage = hk_image_to_handle(&cube_src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstBuffer = hk_buffer_to_handle(&buf),
         .regionCount = 1,
         .pRegions = &i2b_cube,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyImageToBuffer2(hk_cmd_buffer_to_handle(cmd), &i2b_cube_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(agx2_compute_dispatches == 1);
      assert(last_dispatch_groups[0] == 8 && last_dispatch_groups[1] == 8 &&
             last_dispatch_groups[2] == 6);
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);

      /* Site #8d: same-image chained regions (mip 0 -> mip 1, then mip 1 ->
       * mip 0) MUST emit an intra-call compute barrier. */
      const VkImageCopy2 img_chain[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1},
            .extent = {64, 64, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .extent = {64, 64, 1},
         },
      };
      const VkCopyImageInfo2 img_chain_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&dst_img),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstImage = hk_image_to_handle(&dst_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 2,
         .pRegions = img_chain,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      vk_meta_object_list_init(&cmd->vk.meta_objects);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &img_chain_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(stub_pipeline_barrier_calls == 1);
      vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);

      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&buf.vk.base);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }
}

static void
test_gen10_compressed_transfer_pixel_crossover(void)
{
   const VkQueueFlags gfx_queue =
      VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
   const VkQueueFlags async_queue =
      VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
   const struct {
      enum agx_chip chip;
      uint32_t cap_w;
      uint32_t cap_h;
      bool expect_512x512x2_tile;
   } chips[] = {
      /* G17S HAL300 cap: 600,000 px (1000x600 <= cap, 1000x601 > cap). */
      { AGX_CHIP_G17S, 1000, 600, false },
      /* G18G AGX3D cap: 262,144 px (512x512 <= cap, 512x513 > cap). */
      { AGX_CHIP_G18G, 512, 512, true },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c].chip;
      const enum ail_layout_policy policy =
         ail_layout_policy_for_descriptor_generation(
            agx_chip_descriptor_generation(chip));
      assert((uint64_t)chips[c].cap_w * chips[c].cap_h ==
             hk_fs2cs_max_pixels(chip));

      for (unsigned q = 0; q < 2; ++q) {
         const bool has_gfx = q == 0;
         struct hk_instance instance = {0};
         struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
         struct hk_device *dev = calloc(1, sizeof(*dev));
         struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
         struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
         assert(pdev && dev && pool && cmd);

         vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
         instance.vk.base.client_visible = true;
         list_inithead(&instance.vk.debug_utils.callbacks);
         list_inithead(&instance.vk.debug_report.callbacks);
         vk_object_base_init(NULL, &pdev->vk.base,
                             VK_OBJECT_TYPE_PHYSICAL_DEVICE);
         pdev->vk.instance = &instance.vk;
         pdev->dev.chip = chip;
         pdev->dev.params.num_clusters_total = 4;
         pdev->vk.properties.maxImageDimension3D = 2048;
         pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
         pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
         pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
         pdev->queue_families[0].queue_flags =
            has_gfx ? gfx_queue : async_queue;
         pdev->queue_families[0].queue_count = 1;
         pdev->queue_family_count = 1;

         dev->vk.physical = &pdev->vk;
         dev->vk.alloc = *vk_default_allocator();
         dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
         dev->vk.dispatch_table.CmdPushDescriptorSet =
            stub_cmd_push_descriptor_set;
         dev->vk.dispatch_table.CmdPushDescriptorSetKHR =
            stub_cmd_push_descriptor_set;
         dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
         dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
         dev->vk.dispatch_table.CmdPipelineBarrier2 =
            stub_cmd_pipeline_barrier2;
         dev->dev = pdev->dev;
         vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
         vk_object_base_init(&dev->vk, &pool->vk.base,
                             VK_OBJECT_TYPE_COMMAND_POOL);
         assert(hk_device_init_meta(dev) == VK_SUCCESS);

         const struct {
            uint32_t w;
            uint32_t h;
            uint32_t layers;
            bool compressed;
            bool expect_tile_if_gfx;
         } copy_cases[] = {
            /* Small compressed copy stays on Gen10 compute PBE. */
            { 256, 256, 1, true, false },
            /* Exact cap stays on Gen10 compute PBE; cap + 1 row yields to TBDR. */
            { chips[c].cap_w, chips[c].cap_h, 1, true, false },
            { chips[c].cap_w, chips[c].cap_h + 1, 1, true, true },
            /* Full-HD compressed copy yields to 3D TBDR on graphics queues. */
            { 1920, 1080, 1, true, true },
            /* Multi-layer compressed copy scales by total pass pixels. */
            { 512, 512, 2, true, chips[c].expect_512x512x2_tile },
            { 512, 512, 3, true, true },
         };

         for (unsigned i = 0; i < ARRAY_SIZE(copy_cases); ++i) {
            struct hk_image src = {0}, dst = {0};
            struct hk_image *imgs[2] = { &src, &dst };
            for (unsigned j = 0; j < 2; ++j) {
               imgs[j]->vk.base.type = VK_OBJECT_TYPE_IMAGE;
               imgs[j]->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
               imgs[j]->vk.image_type = VK_IMAGE_TYPE_2D;
               imgs[j]->vk.extent =
                  (VkExtent3D){ copy_cases[i].w, copy_cases[i].h, 1 };
               imgs[j]->vk.mip_levels = 1;
               imgs[j]->vk.array_layers = copy_cases[i].layers;
               imgs[j]->vk.samples = VK_SAMPLE_COUNT_1_BIT;
               imgs[j]->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
               imgs[j]->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
               imgs[j]->vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
               imgs[j]->vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
               imgs[j]->plane_count = 1;
               imgs[j]->planes[0].layout = (struct ail_layout){
                  .width_px = copy_cases[i].w,
                  .height_px = copy_cases[i].h,
                  .depth_px = copy_cases[i].layers,
                  .levels = 1,
                  .sample_count_sa = 1,
                  .tiling = AIL_TILING_GPU,
                  .compressed = copy_cases[i].compressed,
                  .renderable = copy_cases[i].compressed,
                  .policy = policy,
                  .g18g = agx_chip_is_agx3d(chip),
                  .format = PIPE_FORMAT_R8G8B8A8_UNORM,
               };
               ail_make_miptree(&imgs[j]->planes[0].layout);
               assert(imgs[j]->planes[0].layout.compressed ==
                      copy_cases[i].compressed);
               imgs[j]->planes[0].addr =
                  0x40000000ull + (uint64_t)j * 0x20000000ull;
            }

            const VkImageCopy2 region = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
               .srcSubresource = {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .mipLevel = 0,
                  .baseArrayLayer = 0,
                  .layerCount = copy_cases[i].layers,
               },
               .dstSubresource = {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .mipLevel = 0,
                  .baseArrayLayer = 0,
                  .layerCount = copy_cases[i].layers,
               },
               .extent = { copy_cases[i].w, copy_cases[i].h, 1 },
            };
            const VkCopyImageInfo2 copy_info = {
               .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
               .srcImage = hk_image_to_handle(&src),
               .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               .dstImage = hk_image_to_handle(&dst),
               .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               .regionCount = 1,
               .pRegions = &region,
            };

            reset_counters();
            init_cmd(cmd, pool, dev);
            hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &copy_info);
            assert(cmd->vk.record_result == VK_SUCCESS);
            if (has_gfx && copy_cases[i].expect_tile_if_gfx) {
               assert(vk_meta_copy_image_gfx_calls == 1);
               assert(agx2_compute_dispatches == 0);
               assert(precomp_dispatches == 0);
            } else {
               assert(vk_meta_copy_image_gfx_calls == 0);
               assert(agx2_compute_dispatches == copy_cases[i].layers);
               assert(last_meta_key_equals("hk-agx3-gen10-copy-image-layout"));
            }
         }

         /* 1:1 RGBA8/BGRA8 blit crossover: large compressed dst yields to
          * 3D TBDR on graphics queues, while small compressed blits, large
          * uncompressed GPU-tiled blits, and async-queue blits stay on compute. */
         const struct {
            uint32_t w;
            uint32_t h;
            bool compressed;
            bool expect_gfx_if_gfx;
         } blit_cases[] = {
            { 256, 256, true, false },
            { chips[c].cap_w, chips[c].cap_h, true, false },
            { chips[c].cap_w, chips[c].cap_h + 1, true, true },
            { 1920, 1080, true, true },
            { 1920, 1080, false, false },
         };

         for (unsigned i = 0; i < ARRAY_SIZE(blit_cases); ++i) {
            struct hk_image src = {0}, dst = {0};
            struct hk_image *imgs[2] = { &src, &dst };
            for (unsigned j = 0; j < 2; ++j) {
               const VkFormat fmt =
                  j ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM;
               imgs[j]->vk.base.type = VK_OBJECT_TYPE_IMAGE;
               imgs[j]->vk.format = fmt;
               imgs[j]->vk.image_type = VK_IMAGE_TYPE_2D;
               imgs[j]->vk.extent =
                  (VkExtent3D){ blit_cases[i].w, blit_cases[i].h, 1 };
               imgs[j]->vk.mip_levels = 1;
               imgs[j]->vk.array_layers = 1;
               imgs[j]->vk.samples = VK_SAMPLE_COUNT_1_BIT;
               imgs[j]->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
               imgs[j]->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
               imgs[j]->vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
               imgs[j]->vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
               imgs[j]->plane_count = 1;
               imgs[j]->planes[0].layout = (struct ail_layout){
                  .width_px = blit_cases[i].w,
                  .height_px = blit_cases[i].h,
                  .depth_px = 1,
                  .levels = 1,
                  .sample_count_sa = 1,
                  .tiling = AIL_TILING_GPU,
                  .compressed = blit_cases[i].compressed,
                  .renderable = blit_cases[i].compressed,
                  .policy = policy,
                  .g18g = agx_chip_is_agx3d(chip),
                  .format = hk_format_to_pipe_format(fmt),
               };
               ail_make_miptree(&imgs[j]->planes[0].layout);
               assert(imgs[j]->planes[0].layout.compressed ==
                      blit_cases[i].compressed);
               imgs[j]->planes[0].addr =
                  0x40000000ull + (uint64_t)j * 0x20000000ull;
            }

            const VkImageBlit2 region = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
               .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
               .srcOffsets = {
                  { 0, 0, 0 },
                  { (int32_t)blit_cases[i].w, (int32_t)blit_cases[i].h, 1 },
               },
               .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
               .dstOffsets = {
                  { 0, 0, 0 },
                  { (int32_t)blit_cases[i].w, (int32_t)blit_cases[i].h, 1 },
               },
            };
            const VkBlitImageInfo2 blit_info = {
               .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
               .srcImage = hk_image_to_handle(&src),
               .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               .dstImage = hk_image_to_handle(&dst),
               .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               .regionCount = 1,
               .pRegions = &region,
               .filter = VK_FILTER_NEAREST,
            };

            reset_counters();
            init_cmd(cmd, pool, dev);
            hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &blit_info);
            assert(cmd->vk.record_result == VK_SUCCESS);
            if (has_gfx && blit_cases[i].expect_gfx_if_gfx) {
               assert(vk_meta_blit_calls == 1);
               assert(agx2_compute_dispatches == 0);
            } else {
               assert(vk_meta_blit_calls == 0);
               assert(agx2_compute_dispatches == 1);
            }
         }

         vk_meta_device_finish(&dev->vk, &dev->meta);
         vk_object_base_finish(&cmd->vk.base);
         vk_object_base_finish(&pool->vk.base);
         vk_object_base_finish(&dev->vk.base);
         vk_object_base_finish(&pdev->vk.base);
         vk_object_base_finish(&instance.vk.base);
         free(cmd);
         free(pool);
         free(dev);
         free(pdev);
      }
   }
}

static void
test_clear_image_rect_subrect(void)
{
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = AGX_CHIP_G16G;

   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   assert(hk_device_init_meta(dev) == VK_SUCCESS);

   struct hk_device_memory mem = {0};
   struct hk_image atlas = {0};
   atlas.vk.image_type = VK_IMAGE_TYPE_2D;
   atlas.vk.format = VK_FORMAT_D16_UNORM;
   atlas.vk.extent = (VkExtent3D){8192, 8192, 1};
   atlas.vk.mip_levels = 1;
   atlas.vk.array_layers = 1;
   atlas.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   atlas.plane_count = 1;
   atlas.planes[0].addr = UINT64_C(0x400000000);
   atlas.planes[0].mem = &mem;
   atlas.planes[0].layout = (struct ail_layout){
      .width_px = 8192,
      .height_px = 8192,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_Z16_UNORM,
   };
   ail_make_miptree(&atlas.planes[0].layout);
   assert(ail_is_level_logically_compressed(&atlas.planes[0].layout, 0));

   const struct ail_tile meta_tile = ail_metadata_tile(&atlas.planes[0].layout);
   assert(meta_tile.width_el == 16 && meta_tile.height_el == 16);
   const uint32_t meta_w = ail_metadata_width_tl(&atlas.planes[0].layout, 0);
   const uint32_t meta_h = ail_metadata_height_tl(&atlas.planes[0].layout, 0);
   assert(meta_w == 512 && meta_h == 512);

   const uint32_t clear_one[4] = {fui(1.0f), 0, 0, 0};
   const uint32_t clear_zero[4] = {fui(0.0f), 0, 0, 0};

   /* 1. 4-quadrant 8192x8192 Z16_UNORM sub-rect clears on M4 (G16G): verify
    * exact grid dimensions, tile offsets, body/meta bases, and packed clear. */
   const VkRect2D quadrants[4] = {
      {{0, 0}, {4096, 4096}},
      {{4096, 0}, {4096, 4096}},
      {{0, 4096}, {4096, 4096}},
      {{4096, 4096}, {4096, 4096}},
   };
   for (unsigned q = 0; q < ARRAY_SIZE(quadrants); ++q) {
      reset_counters();
      init_cmd(cmd, pool, dev);
      cmd->zclear.enabled = true;
      assert(hk_clear_image_rect(cmd, &atlas, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0,
                                 &quadrants[q], clear_one));
      assert(fast_clear_dispatch_count == 1);
      assert(fast_clear_dispatches[0].barrier == AGX_BARRIER_OVERLAP);
      assert(fast_clear_dispatches[0].grid.count[0] == 256);
      assert(fast_clear_dispatches[0].grid.count[1] == 256);
      assert(fast_clear_dispatches[0].grid.count[2] == 1);
      assert(fast_clear_dispatches[0].args.width_tl == meta_w);
      assert(fast_clear_dispatches[0].args.height_tl == meta_h);
      assert(fast_clear_dispatches[0].args.tile_x_off ==
             (uint32_t)quadrants[q].offset.x / 16u);
      assert(fast_clear_dispatches[0].args.tile_y_off ==
             (uint32_t)quadrants[q].offset.y / 16u);
      assert(fast_clear_dispatches[0].args.body == atlas.planes[0].addr);
      assert(fast_clear_dispatches[0].args.meta ==
             atlas.planes[0].addr + atlas.planes[0].layout.metadata_offset_B);
      assert(fast_clear_dispatches[0].args.a == 0xffffffffu);
      assert(fast_clear_dispatches[0].args.b == 0xffffffffu);
      assert(fast_clear_dispatches[0].args.c == 0xffffffffu);
      assert(fast_clear_dispatches[0].args.d == 0xffffffffu);
      /* Partial sub-rect clear must never populate uniform full-level zclear. */
      assert(cmd->zclear.layer_count == 0);
      vk_object_base_finish(&cmd->vk.base);
   }

   /* 2. hk_zclear state: full-level mip-0 sets tracked uniform depth; a
    * subsequent sub-rect clear invalidates the tracked entry without leaving
    * stale full-level state; re-clearing full-level restores tracking. */
   {
      const VkRect2D full_rect = {{0, 0}, {8192, 8192}};
      reset_counters();
      init_cmd(cmd, pool, dev);
      cmd->zclear.enabled = true;
      assert(hk_clear_image_rect(cmd, &atlas, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0,
                                 &full_rect, clear_one));
      assert(fast_clear_dispatch_count == 1);
      assert(fast_clear_dispatches[0].grid.count[0] == meta_w);
      assert(fast_clear_dispatches[0].grid.count[1] == meta_h);
      assert(fast_clear_dispatches[0].args.tile_x_off == 0);
      assert(fast_clear_dispatches[0].args.tile_y_off == 0);
      assert(cmd->zclear.layer_count == 1);
      assert(cmd->zclear.layers[0].value == 0xffffu);
      assert(cmd->zclear.layers[0].format == PIPE_FORMAT_Z16_UNORM);

      assert(hk_clear_image_rect(cmd, &atlas, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0,
                                 &quadrants[1], clear_zero));
      assert(fast_clear_dispatch_count == 2);
      assert(cmd->zclear.layer_count == 0);

      assert(hk_clear_image_rect(cmd, &atlas, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0,
                                 &full_rect, clear_zero));
      assert(fast_clear_dispatch_count == 3);
      assert(cmd->zclear.layer_count == 1);
      assert(cmd->zclear.layers[0].value == 0u);
      vk_object_base_finish(&cmd->vk.base);
   }

   /* 3. Non-POT edge alignment (100x100 Z16_UNORM, 7x7 metadata tiles):
    * right/bottom edges flush with level_extent are accepted even when not a
    * multiple of 16, while interior unaligned edges or origins are rejected. */
   {
      struct hk_image npot = atlas;
      npot.vk.extent = (VkExtent3D){100, 100, 1};
      npot.planes[0].layout = (struct ail_layout){
         .width_px = 100,
         .height_px = 100,
         .depth_px = 1,
         .levels = 1,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_Z16_UNORM,
      };
      ail_make_miptree(&npot.planes[0].layout);
      assert(ail_is_level_logically_compressed(&npot.planes[0].layout, 0));
      assert(ail_metadata_width_tl(&npot.planes[0].layout, 0) == 7);
      assert(ail_metadata_height_tl(&npot.planes[0].layout, 0) == 7);

      const VkRect2D edge_ok = {{32, 48}, {68, 52}};
      reset_counters();
      init_cmd(cmd, pool, dev);
      assert(hk_clear_image_rect(cmd, &npot, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0,
                                 &edge_ok, clear_one));
      assert(fast_clear_dispatch_count == 1);
      assert(fast_clear_dispatches[0].args.tile_x_off == 2);
      assert(fast_clear_dispatches[0].args.tile_y_off == 3);
      assert(fast_clear_dispatches[0].grid.count[0] == 5);
      assert(fast_clear_dispatches[0].grid.count[1] == 4);

      const VkRect2D bad_rects[] = {
         {{0, 0}, {50, 100}},    /* interior unaligned x1 */
         {{0, 0}, {100, 50}},    /* interior unaligned y1 */
         {{8, 0}, {92, 100}},    /* unaligned x0 */
         {{0, 8}, {100, 92}},    /* unaligned y0 */
         {{32, 0}, {80, 100}},   /* x1 > level width */
         {{-16, 0}, {32, 32}},   /* negative offset */
         {{0, 0}, {0, 32}},      /* empty extent */
      };
      for (unsigned i = 0; i < ARRAY_SIZE(bad_rects); ++i) {
         reset_counters();
         assert(!hk_clear_image_rect(cmd, &npot, VK_IMAGE_ASPECT_DEPTH_BIT, 0,
                                     0, &bad_rects[i], clear_one));
         assert(fast_clear_dispatch_count == 0);
      }
      vk_object_base_finish(&cmd->vk.base);
   }

   /* 4. Z32_FLOAT mip-1 clear: dispatches properly and does not populate
    * mip-0-only hk_zclear state. */
   {
      struct hk_image z32 = atlas;
      z32.vk.format = VK_FORMAT_D32_SFLOAT;
      z32.vk.extent = (VkExtent3D){128, 128, 1};
      z32.vk.mip_levels = 2;
      z32.planes[0].layout = (struct ail_layout){
         .width_px = 128,
         .height_px = 128,
         .depth_px = 1,
         .levels = 2,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_Z32_FLOAT,
      };
      ail_make_miptree(&z32.planes[0].layout);
      assert(ail_is_level_logically_compressed(&z32.planes[0].layout, 1));

      const uint32_t clear_half[4] = {fui(0.5f), 0, 0, 0};
      const uint32_t clear_03[4] = {fui(0.3f), 0, 0, 0};
      const VkRect2D mip1_rect = {{0, 0}, {64, 64}};
      reset_counters();
      init_cmd(cmd, pool, dev);
      cmd->zclear.enabled = true;
      assert(hk_clear_image_rect(cmd, &z32, VK_IMAGE_ASPECT_DEPTH_BIT, 1, 0,
                                 &mip1_rect, clear_half));
      assert(fast_clear_dispatch_count == 1);
      assert(fast_clear_dispatches[0].grid.count[0] == 4);
      assert(fast_clear_dispatches[0].grid.count[1] == 4);
      assert(fast_clear_dispatches[0].args.a == fui(0.5f));
      assert(cmd->zclear.layer_count == 0);

      /* Z32_FLOAT 0.3f preserves exact IEEE-754 float bits (0x3e99999a). */
      assert(hk_clear_image_rect(cmd, &z32, VK_IMAGE_ASPECT_DEPTH_BIT, 1, 0,
                                 &mip1_rect, clear_03));
      assert(fast_clear_dispatch_count == 2);
      assert(fast_clear_dispatches[1].args.a == UINT32_C(0x3e99999a));
      assert(fast_clear_dispatches[1].args.b == UINT32_C(0x3e99999a));
      assert(fast_clear_dispatches[1].args.c == UINT32_C(0x3e99999a));
      assert(fast_clear_dispatches[1].args.d == UINT32_C(0x3e99999a));
      vk_object_base_finish(&cmd->vk.base);
   }

   /* 4b. Z16_UNORM exact double-precision float->unorm16 rounding: verifies
    * 0.3f packs to 0x4ccd (19661, matching Apple GPU rasterization & Vulkan
    * fixed-point conversion) rather than float32 double-rounded 0x4ccc, across
    * hk_pack_z16_unorm(), hk_clear_image_rect(), hk_clear_image(), and
    * hk_zclear_note_clear_aspect(). */
   {
      const struct {
         float depth;
         uint16_t expected;
      } z16_cases[] = {
         { 0.0f,  0x0000u },
         { 0.1f,  0x199au },
         { 0.2f,  0x3333u },
         { 0.25f, 0x4000u },
         { 0.3f,  0x4ccdu },
         { 0.4f,  0x6666u },
         { 0.5f,  0x8000u },
         { 0.6f,  0x9999u },
         { 0.7f,  0xb332u },
         { 0.75f, 0xbfffu },
         { 0.8f,  0xccccu },
         { 0.9f,  0xe665u },
         { 1.0f,  0xffffu },
         { -0.0f, 0x0000u },
         { -0.1f, 0x0000u },
         { 1.5f,  0xffffu },
         { NAN,   0x0000u },
      };
      const VkRect2D full_rect = {{0, 0}, {8192, 8192}};
      for (unsigned i = 0; i < ARRAY_SIZE(z16_cases); ++i) {
         const uint16_t packed = hk_pack_z16_unorm(z16_cases[i].depth);
         assert(packed == z16_cases[i].expected);

         const uint32_t words[4] = {fui(z16_cases[i].depth), 0, 0, 0};
         const uint32_t splat =
            (uint32_t)z16_cases[i].expected |
            ((uint32_t)z16_cases[i].expected << 16);
         reset_counters();
         init_cmd(cmd, pool, dev);
         cmd->zclear.enabled = true;
         assert(hk_clear_image_rect(cmd, &atlas, VK_IMAGE_ASPECT_DEPTH_BIT, 0,
                                    0, &full_rect, words));
         assert(fast_clear_dispatch_count == 1);
         assert(fast_clear_dispatches[0].args.a == splat);
         assert(fast_clear_dispatches[0].args.b == splat);
         assert(fast_clear_dispatches[0].args.c == splat);
         assert(fast_clear_dispatches[0].args.d == splat);
         assert(cmd->zclear.layer_count == 1);
         assert(cmd->zclear.layers[0].value == z16_cases[i].expected);
         vk_object_base_finish(&cmd->vk.base);
      }

      /* Full-image vkCmdClearDepthStencilImage path (hk_clear_image) and
       * hk_zclear_note_clear_aspect() also pack 0.3f -> 0x4ccd. */
      const uint32_t clear_03[4] = {fui(0.3f), 0, 0, 0};
      const VkImageSubresourceRange full_range = {
         .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
         .baseMipLevel = 0,
         .levelCount = 1,
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      cmd->zclear.enabled = true;
      hk_clear_image(cmd, &atlas, PIPE_FORMAT_NONE, clear_03, &full_range,
                     true);
      assert(fast_clear_dispatch_count == 1);
      assert(fast_clear_dispatches[0].args.a == UINT32_C(0x4ccd4ccd));
      assert(fast_clear_dispatches[0].args.b == UINT32_C(0x4ccd4ccd));
      assert(fast_clear_dispatches[0].args.c == UINT32_C(0x4ccd4ccd));
      assert(fast_clear_dispatches[0].args.d == UINT32_C(0x4ccd4ccd));
      assert(cmd->zclear.layer_count == 1);
      assert(cmd->zclear.layers[0].value == 0x4ccdu);
      vk_object_base_finish(&cmd->vk.base);

      reset_counters();
      init_cmd(cmd, pool, dev);
      cmd->zclear.enabled = true;
      const VkClearDepthStencilValue ds_03 = {.depth = 0.3f, .stencil = 0};
      hk_zclear_note_clear_aspect(cmd, &atlas, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                  &ds_03, false);
      assert(cmd->zclear.layer_count == 1);
      assert(cmd->zclear.layers[0].value == 0x4ccdu);
      vk_object_base_finish(&cmd->vk.base);
   }

   /* 5. Rejections: stencil aspect, MSAA, uncompressed depth, and chips where
    * raw metadata writes leave stale texture metadata. */
   {
      reset_counters();
      init_cmd(cmd, pool, dev);
      assert(!hk_clear_image_rect(cmd, &atlas, VK_IMAGE_ASPECT_STENCIL_BIT, 0,
                                  0, &quadrants[0], clear_one));
      assert(!hk_clear_image_rect(cmd, &atlas,
                                  VK_IMAGE_ASPECT_DEPTH_BIT |
                                     VK_IMAGE_ASPECT_STENCIL_BIT,
                                  0, 0, &quadrants[0], clear_one));

      struct hk_image msaa = atlas;
      msaa.vk.samples = VK_SAMPLE_COUNT_4_BIT;
      msaa.planes[0].layout = (struct ail_layout){
         .width_px = 256,
         .height_px = 256,
         .depth_px = 1,
         .levels = 1,
         .sample_count_sa = 4,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_Z16_UNORM,
      };
      ail_make_miptree(&msaa.planes[0].layout);
      const VkRect2D r64 = {{0, 0}, {64, 64}};
      assert(!hk_clear_image_rect(cmd, &msaa, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0,
                                  &r64, clear_one));

      struct hk_image uncomp = atlas;
      uncomp.planes[0].layout.compressed = false;
      assert(!hk_clear_image_rect(cmd, &uncomp, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0,
                                  &quadrants[0], clear_one));
      assert(fast_clear_dispatch_count == 0);

      const enum agx_chip stale_meta_chips[] = {
         AGX_CHIP_G17G,
         AGX_CHIP_G17S,
         AGX_CHIP_G18G,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(stale_meta_chips); ++i) {
         dev->dev.chip = stale_meta_chips[i];
         assert(!hk_clear_image_rect(cmd, &atlas, VK_IMAGE_ASPECT_DEPTH_BIT, 0,
                                     0, &quadrants[0], clear_one));
         assert(fast_clear_dispatch_count == 0);
      }

      /* Both AGX2 (G14G) and G17P accept with OVERLAP, falling back to ALL
       * under FULLCDMBARRIER. */
      dev->dev.chip = AGX_CHIP_G14G;
      assert(hk_clear_image_rect(cmd, &atlas, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0,
                                 &quadrants[0], clear_one));
      assert(fast_clear_dispatch_count == 1);
      assert(fast_clear_dispatches[0].barrier == AGX_BARRIER_OVERLAP);

      dev->dev.chip = AGX_CHIP_G17P;
      assert(hk_clear_image_rect(cmd, &atlas, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0,
                                 &quadrants[2], clear_one));
      assert(fast_clear_dispatch_count == 2);
      assert(fast_clear_dispatches[1].barrier == AGX_BARRIER_OVERLAP);

      dev->perftest |= HK_PERF_FULLCDMBARRIER;
      assert(hk_clear_image_rect(cmd, &atlas, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0,
                                 &quadrants[1], clear_one));
      assert(fast_clear_dispatch_count == 3);
      assert(fast_clear_dispatches[2].barrier == AGX_BARRIER_ALL);
      dev->perftest &= ~HK_PERF_FULLCDMBARRIER;
      vk_object_base_finish(&cmd->vk.base);
   }

   vk_meta_device_finish(&dev->vk, &dev->meta);
   vk_object_base_finish(&pool->vk.base);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

static void
test_g17p_block_copy_image(void)
{
   /* Pure planner contract: supported modes, tile strides, and 32x32 tile
    * overlap checks. */
   const struct {
      enum hk_g17p_comp_src_copy_mode mode;
      bool supported;
      uint32_t stride_B;
   } mode_cases[] = {
      { HK_G17P_COMP_SRC_COPY_UNSUPPORTED, false, 0 },
      { HK_G17P_COMP_SRC_COPY_R8, true, 4 },
      { HK_G17P_COMP_SRC_COPY_R8G8, true, 4 },
      { HK_G17P_COMP_SRC_COPY_R16, true, 4 },
      { HK_G17P_COMP_SRC_COPY_R8G8B8A8, true, 4 },
      { HK_G17P_COMP_SRC_COPY_R16G16, true, 4 },
      { HK_G17P_COMP_SRC_COPY_R32, true, 4 },
      { HK_G17P_COMP_SRC_COPY_R10G10B10A2, false, 0 },
      { HK_G17P_COMP_SRC_COPY_R16G16B16A16, true, 8 },
      { HK_G17P_COMP_SRC_COPY_R32G32, true, 8 },
      { HK_G17P_COMP_SRC_COPY_R32G32B32A32, true, 16 },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(mode_cases); ++i) {
      uint32_t stride = 99;
      assert(hk_g17p_block_copy_dst_mode_supported(mode_cases[i].mode,
                                                   &stride) ==
             mode_cases[i].supported);
      assert(stride == mode_cases[i].stride_B);
   }

   const struct hk_g17p_block_tile_rect r0 = { 0, 0, 1, 0, 0, 32, 32 };
   const struct hk_g17p_block_tile_rect r1 = { 0, 0, 1, 32, 0, 32, 32 };
   const struct hk_g17p_block_tile_rect r2 = { 0, 0, 1, 16, 0, 32, 32 };
   const struct hk_g17p_block_tile_rect r3 = { 0, 1, 1, 0, 0, 32, 32 };
   const struct hk_g17p_block_tile_rect r4 = { 1, 0, 1, 0, 0, 32, 32 };
   assert(!hk_g17p_block_tile_rects_overlap(&r0, &r1));
   assert(hk_g17p_block_tile_rects_overlap(&r0, &r2));
   assert(!hk_g17p_block_tile_rects_overlap(&r0, &r3));
   assert(!hk_g17p_block_tile_rects_overlap(&r0, &r4));

   const enum agx_chip chips[] = { AGX_CHIP_G17P, AGX_CHIP_G16G };
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = chips[c];
      pdev->dev.params.num_clusters_total = 1;
      pdev->vk.properties.maxImageDimension3D = 2048;
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
      pdev->queue_families[0].queue_flags =
         VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
      pdev->queue_families[0].queue_count = 1;
      pdev->queue_family_count = 1;

      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR =
         stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base,
                          VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      /* All 9 supported compressed format classes (including STORAGE_BIT UAV+RT
       * targets and cross-class bitwise reinterpretations). */
      const struct {
         VkFormat src_fmt;
         VkFormat dst_fmt;
         uint32_t w, h, layers;
         bool src_linear;
         bool src_3d;
      } pass_cases[] = {
         { VK_FORMAT_R8_UNORM, VK_FORMAT_R8_UNORM, 1920, 1080, 1, false, false },
         { VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM, 1280, 720, 1, false, false },
         { VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_SFLOAT, 1280, 720, 1, false, false },
         { VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB, 1920, 1080, 1, false, false },
         { VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM, 1920, 1080, 1, false, false },
         { VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_SFLOAT, 1280, 720, 1, false, false },
         { VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SFLOAT, 1280, 720, 1, false, false },
         { VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, 1920, 1080, 1, false, false },
         { VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, 1024, 1024, 1, false, false },
         { VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, 1024, 768, 1, false, false },
         /* Cross-class bitwise copies. */
         { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32_UINT, 1280, 720, 1, false, false },
         { VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32_UINT, 1280, 720, 1, false, false },
         { VK_FORMAT_R8G8_UNORM, VK_FORMAT_R16_UINT, 512, 512, 1, false, false },
         /* Multi-layer cubemap UAV+RT copy. */
         { VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, 512, 512, 6, false, false },
         /* Linear -> compressed 2D copy. */
         { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, 1920, 1080, 1, true, false },
         /* 3D slice -> compressed 2D array copy. */
         { VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, 128, 128, 4, false, true },
      };

      for (unsigned i = 0; i < ARRAY_SIZE(pass_cases); ++i) {
         struct hk_image src = {0}, dst = {0};
         src.vk.base.type = VK_OBJECT_TYPE_IMAGE;
         src.vk.format = pass_cases[i].src_fmt;
         src.vk.image_type =
            pass_cases[i].src_3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
         src.vk.extent = (VkExtent3D){
            pass_cases[i].w, pass_cases[i].h,
            pass_cases[i].src_3d ? pass_cases[i].layers : 1,
         };
         src.vk.mip_levels = 1;
         src.vk.array_layers = pass_cases[i].src_3d ? 1 : pass_cases[i].layers;
         src.vk.samples = VK_SAMPLE_COUNT_1_BIT;
         src.vk.tiling = pass_cases[i].src_linear ? VK_IMAGE_TILING_LINEAR
                                                  : VK_IMAGE_TILING_OPTIMAL;
         src.vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_STORAGE_BIT;
         src.plane_count = 1;
         src.planes[0].layout = (struct ail_layout){
            .width_px = pass_cases[i].w,
            .height_px = pass_cases[i].h,
            .depth_px = pass_cases[i].layers,
            .levels = 1,
            .sample_count_sa = 1,
            .tiling = pass_cases[i].src_linear ? AIL_TILING_LINEAR
                                               : AIL_TILING_GPU,
            .compressed = !pass_cases[i].src_linear && !pass_cases[i].src_3d,
            .format = hk_format_to_pipe_format(pass_cases[i].src_fmt),
         };
         ail_make_miptree(&src.planes[0].layout);
         src.planes[0].addr = 0x40000000ull;

         dst.vk.base.type = VK_OBJECT_TYPE_IMAGE;
         dst.vk.format = pass_cases[i].dst_fmt;
         dst.vk.image_type = VK_IMAGE_TYPE_2D;
         dst.vk.extent = (VkExtent3D){ pass_cases[i].w, pass_cases[i].h, 1 };
         dst.vk.mip_levels = 1;
         dst.vk.array_layers = pass_cases[i].layers;
         dst.vk.samples = VK_SAMPLE_COUNT_1_BIT;
         dst.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         dst.vk.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_STORAGE_BIT;
         dst.plane_count = 1;
         dst.planes[0].layout = (struct ail_layout){
            .width_px = pass_cases[i].w,
            .height_px = pass_cases[i].h,
            .depth_px = pass_cases[i].layers,
            .levels = 1,
            .sample_count_sa = 1,
            .tiling = AIL_TILING_GPU,
            .compressed = true,
            .format = hk_format_to_pipe_format(pass_cases[i].dst_fmt),
         };
         ail_make_miptree(&dst.planes[0].layout);
         assert(dst.planes[0].layout.compressed);
         dst.planes[0].addr = 0x80000000ull;

         const VkImageCopy2 region = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            .srcSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .mipLevel = 0,
               .baseArrayLayer = 0,
               .layerCount = pass_cases[i].src_3d ? 1 : pass_cases[i].layers,
            },
            .dstSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .mipLevel = 0,
               .baseArrayLayer = 0,
               .layerCount = pass_cases[i].layers,
            },
            .extent = {
               pass_cases[i].w, pass_cases[i].h,
               pass_cases[i].src_3d ? pass_cases[i].layers : 1,
            },
         };
         const VkCopyImageInfo2 copy_info = {
            .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
            .srcImage = hk_image_to_handle(&src),
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = hk_image_to_handle(&dst),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &region,
         };

         reset_counters();
         init_cmd(cmd, pool, dev);
         hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &copy_info);
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(vk_meta_copy_image_gfx_calls == 0);
         assert(precomp_dispatches == 0);
         assert(agx2_compute_dispatches == pass_cases[i].layers);
         assert(last_meta_key_equals("hk-g17p-block-copy-image-layout"));
         assert(last_dispatch_groups[0] == DIV_ROUND_UP(pass_cases[i].w, 32u));
         assert(last_dispatch_groups[1] == DIV_ROUND_UP(pass_cases[i].h, 32u));
         assert(last_dispatch_groups[2] == 1);
      }

      /* 32x32 aligned sub-rect + disjoint multi-region pass; unaligned,
       * overlapping multi-region, demoted storage_decomp, and self-overlap
       * fall back to the graphics path. */
      struct hk_image src = {0}, dst = {0};
      struct hk_image *imgs[2] = { &src, &dst };
      for (unsigned j = 0; j < 2; ++j) {
         imgs[j]->vk.base.type = VK_OBJECT_TYPE_IMAGE;
         imgs[j]->vk.format = VK_FORMAT_R16G16B16A16_SFLOAT;
         imgs[j]->vk.image_type = VK_IMAGE_TYPE_2D;
         imgs[j]->vk.extent = (VkExtent3D){ 256, 256, 1 };
         imgs[j]->vk.mip_levels = 1;
         imgs[j]->vk.array_layers = 1;
         imgs[j]->vk.samples = VK_SAMPLE_COUNT_1_BIT;
         imgs[j]->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         imgs[j]->vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                             VK_IMAGE_USAGE_SAMPLED_BIT |
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_STORAGE_BIT;
         imgs[j]->plane_count = 1;
         imgs[j]->planes[0].layout = (struct ail_layout){
            .width_px = 256,
            .height_px = 256,
            .depth_px = 1,
            .levels = 1,
            .sample_count_sa = 1,
            .tiling = AIL_TILING_GPU,
            .compressed = true,
            .format = PIPE_FORMAT_R16G16B16A16_FLOAT,
         };
         ail_make_miptree(&imgs[j]->planes[0].layout);
         imgs[j]->planes[0].addr = 0x40000000ull + (uint64_t)j * 0x20000000ull;
      }

      const VkImageCopy2 disjoint[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .srcOffset = { 0, 0, 0 },
            .dstOffset = { 32, 64, 0 },
            .extent = { 64, 96, 1 },
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .srcOffset = { 64, 0, 0 },
            .dstOffset = { 96, 64, 0 },
            .extent = { 64, 96, 1 },
         },
      };
      VkCopyImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&dst),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 2,
         .pRegions = disjoint,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_copy_image_gfx_calls == 0);
      assert(agx2_compute_dispatches == 2);
      assert(last_meta_key_equals("hk-g17p-block-copy-image-layout"));

      /* Overlapping destination tiles fall back. */
      VkImageCopy2 overlap[2] = { disjoint[0], disjoint[0] };
      info.pRegions = overlap;
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_copy_image_gfx_calls == 2);
      assert(agx2_compute_dispatches == 0);

      /* Unaligned sub-rect falls back. */
      VkImageCopy2 unaligned = disjoint[0];
      unaligned.dstOffset.x = 16;
      info.regionCount = 1;
      info.pRegions = &unaligned;
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_copy_image_gfx_calls == 1);
      assert(agx2_compute_dispatches == 0);

      /* Demoted g17p_storage_decomp falls back. */
      dst.g17p_storage_decomp = true;
      dst.g17p_storage_demoted = 1;
      info.pRegions = &disjoint[0];
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_copy_image_gfx_calls == 1);
      assert(agx2_compute_dispatches == 0);

      /* Self-copy on the same slice falls back. */
      dst.g17p_storage_demoted = 0;
      info.srcImage = hk_image_to_handle(&dst);
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_copy_image_gfx_calls == 1);
      assert(agx2_compute_dispatches == 0);

      /* Self-copy across disjoint layers rejects VA-aliased images
       * unconditionally, matching block-blit. */
      dst.vk.array_layers = 2;
      dst.planes[0].layout.depth_px = 2;
      ail_make_miptree(&dst.planes[0].layout);
      VkImageCopy2 disjoint_layer = disjoint[0];
      disjoint_layer.srcSubresource.baseArrayLayer = 0;
      disjoint_layer.dstSubresource.baseArrayLayer = 1;
      info.pRegions = &disjoint_layer;
      dst.has_va_alias = 1;
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_copy_image_gfx_calls == 1);
      assert(agx2_compute_dispatches == 0);
      dst.has_va_alias = 0;

      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }
}

static void
test_g17p_block_resolve_image(void)
{
   /* Verify format classification, sRGB PBE stripping (preserving BGRA),
    * tile strides, and rejections of unsupported formats. */
   const struct {
      VkFormat fmt;
      bool ok;
      enum hk_g17p_block_xfer_fmt expected;
      VkFormat pbe_fmt;
      uint32_t stride;
      bool is_int;
      bool is_sint;
   } fmt_cases[] = {
      { VK_FORMAT_R8_UNORM, true, HK_G17P_BLOCK_XFER_U8NORM_1, VK_FORMAT_R8_UNORM, 4, false, false },
      { VK_FORMAT_R8_SRGB, true, HK_G17P_BLOCK_XFER_SRGBA8_1, VK_FORMAT_R8_UNORM, 4, false, false },
      { VK_FORMAT_R8G8_SRGB, true, HK_G17P_BLOCK_XFER_SRGBA8_2, VK_FORMAT_R8G8_UNORM, 4, false, false },
      { VK_FORMAT_R8G8B8A8_UNORM, true, HK_G17P_BLOCK_XFER_U8NORM_4, VK_FORMAT_R8G8B8A8_UNORM, 4, false, false },
      { VK_FORMAT_B8G8R8A8_SRGB, true, HK_G17P_BLOCK_XFER_SRGBA8_4, VK_FORMAT_B8G8R8A8_UNORM, 4, false, false },
      { VK_FORMAT_A2B10G10R10_UNORM_PACK32, true, HK_G17P_BLOCK_XFER_RGB10A2, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, false, false },
      { VK_FORMAT_A2R10G10B10_UNORM_PACK32, true, HK_G17P_BLOCK_XFER_RGB10A2, VK_FORMAT_A2R10G10B10_UNORM_PACK32, 4, false, false },
      { VK_FORMAT_B10G11R11_UFLOAT_PACK32, true, HK_G17P_BLOCK_XFER_RG11B10F, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4, false, false },
      { VK_FORMAT_R16G16_SFLOAT, true, HK_G17P_BLOCK_XFER_F16_2, VK_FORMAT_R16G16_SFLOAT, 4, false, false },
      { VK_FORMAT_R16G16B16A16_SFLOAT, true, HK_G17P_BLOCK_XFER_F16_4, VK_FORMAT_R16G16B16A16_SFLOAT, 8, false, false },
      { VK_FORMAT_R32G32B32A32_SFLOAT, true, HK_G17P_BLOCK_XFER_F32_4, VK_FORMAT_R32G32B32A32_SFLOAT, 16, false, false },
      { VK_FORMAT_R8G8B8A8_UINT, true, HK_G17P_BLOCK_XFER_I8_4, VK_FORMAT_R8G8B8A8_UINT, 4, true, false },
      { VK_FORMAT_R16G16B16A16_SINT, true, HK_G17P_BLOCK_XFER_I16_4, VK_FORMAT_R16G16B16A16_SINT, 8, true, true },
      { VK_FORMAT_R32_UINT, true, HK_G17P_BLOCK_XFER_I32_1, VK_FORMAT_R32_UINT, 4, true, false },
      { VK_FORMAT_R16G16B16A16_UNORM, false, HK_G17P_BLOCK_XFER_NONE, VK_FORMAT_UNDEFINED, 0, false, false },
      { VK_FORMAT_A2B10G10R10_UINT_PACK32, false, HK_G17P_BLOCK_XFER_NONE, VK_FORMAT_UNDEFINED, 0, false, false },
      { VK_FORMAT_D32_SFLOAT, false, HK_G17P_BLOCK_XFER_NONE, VK_FORMAT_UNDEFINED, 0, false, false },
      { VK_FORMAT_BC7_UNORM_BLOCK, false, HK_G17P_BLOCK_XFER_NONE, VK_FORMAT_UNDEFINED, 0, false, false },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(fmt_cases); ++i) {
      struct hk_g17p_block_xfer_format_desc desc;
      assert(hk_g17p_block_xfer_format_info(fmt_cases[i].fmt, &desc) ==
             fmt_cases[i].ok);
      assert(desc.fmt == fmt_cases[i].expected);
      assert(desc.pbe_view_format == fmt_cases[i].pbe_fmt);
      assert(desc.tile_stride_B == fmt_cases[i].stride);
      assert(desc.is_int == fmt_cases[i].is_int);
      assert(desc.is_sint == fmt_cases[i].is_sint);
   }

   const enum agx_chip chips[] = { AGX_CHIP_G17P, AGX_CHIP_G16G };
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = chips[c];
      pdev->dev.params.num_clusters_total = 1;
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
      pdev->queue_families[0].queue_flags =
         VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
      pdev->queue_families[0].queue_count = 1;
      pdev->queue_family_count = 1;

      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR =
         stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base,
                          VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      const struct {
         VkFormat fmt;
         uint32_t w, h, layers;
         VkSampleCountFlagBits samples;
         bool src_compressed;
         bool has_mode;
         VkResolveModeFlagBits mode;
         VkResolveImageFlagsKHR flags;
      } pass_cases[] = {
         { VK_FORMAT_R8G8B8A8_UNORM, 1920, 1080, 1, VK_SAMPLE_COUNT_4_BIT, true, false, 0, 0 },
         { VK_FORMAT_R8G8B8A8_SRGB, 1920, 1080, 1, VK_SAMPLE_COUNT_4_BIT, true, false, 0, 0 },
         { VK_FORMAT_B8G8R8A8_SRGB, 1920, 1080, 1, VK_SAMPLE_COUNT_4_BIT, true, true, VK_RESOLVE_MODE_AVERAGE_BIT, VK_RESOLVE_IMAGE_SKIP_TRANSFER_FUNCTION_BIT_KHR },
         { VK_FORMAT_R16G16B16A16_SFLOAT, 1920, 1080, 1, VK_SAMPLE_COUNT_4_BIT, true, false, 0, 0 },
         { VK_FORMAT_R16G16_SFLOAT, 1280, 720, 1, VK_SAMPLE_COUNT_2_BIT, true, true, VK_RESOLVE_MODE_MIN_BIT, 0 },
         { VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1920, 1080, 1, VK_SAMPLE_COUNT_4_BIT, true, true, VK_RESOLVE_MODE_MAX_BIT, 0 },
         { VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1920, 1080, 1, VK_SAMPLE_COUNT_4_BIT, false, false, 0, 0 },
         { VK_FORMAT_R8_UNORM, 1280, 720, 4, VK_SAMPLE_COUNT_4_BIT, true, false, 0, 0 },
         { VK_FORMAT_R32_SFLOAT, 1280, 720, 1, VK_SAMPLE_COUNT_2_BIT, false, true, VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, 0 },
         { VK_FORMAT_R8G8B8A8_UINT, 512, 512, 1, VK_SAMPLE_COUNT_4_BIT, true, false, 0, 0 },
         { VK_FORMAT_R16G16B16A16_SINT, 512, 512, 1, VK_SAMPLE_COUNT_2_BIT, true, true, VK_RESOLVE_MODE_MAX_BIT, 0 },
      };

      for (unsigned i = 0; i < ARRAY_SIZE(pass_cases); ++i) {
         struct hk_image src = {0}, dst = {0};
         for (unsigned j = 0; j < 2; ++j) {
            struct hk_image *img = j ? &dst : &src;
            img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
            img->vk.format = pass_cases[i].fmt;
            img->vk.image_type = VK_IMAGE_TYPE_2D;
            img->vk.extent = (VkExtent3D){ pass_cases[i].w, pass_cases[i].h, 1 };
            img->vk.mip_levels = 1;
            img->vk.array_layers = pass_cases[i].layers;
            img->vk.samples =
               j ? VK_SAMPLE_COUNT_1_BIT : pass_cases[i].samples;
            img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
            img->vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            img->plane_count = 1;
            img->planes[0].layout = (struct ail_layout){
               .width_px = pass_cases[i].w,
               .height_px = pass_cases[i].h,
               .depth_px = pass_cases[i].layers,
               .levels = 1,
               .sample_count_sa = j ? 1 : pass_cases[i].samples,
               .tiling = AIL_TILING_GPU,
               .compressed = j ? true : pass_cases[i].src_compressed,
               .format = hk_format_to_pipe_format(pass_cases[i].fmt),
            };
            ail_make_miptree(&img->planes[0].layout);
            img->planes[0].addr =
               0x40000000ull + (uint64_t)j * 0x40000000ull;
         }
         assert(dst.planes[0].layout.compressed);

         const VkImageResolve2 region = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
            .srcSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .mipLevel = 0,
               .baseArrayLayer = 0,
               .layerCount = pass_cases[i].layers,
            },
            .dstSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .mipLevel = 0,
               .baseArrayLayer = 0,
               .layerCount = pass_cases[i].layers,
            },
            .extent = { pass_cases[i].w, pass_cases[i].h, 1 },
         };
         const VkResolveImageModeInfoKHR mode_info = {
            .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_MODE_INFO_KHR,
            .flags = pass_cases[i].flags,
            .resolveMode = pass_cases[i].mode,
         };
         const VkResolveImageInfo2 resolve_info = {
            .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
            .pNext = pass_cases[i].has_mode ? &mode_info : NULL,
            .srcImage = hk_image_to_handle(&src),
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = hk_image_to_handle(&dst),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &region,
         };

         reset_counters();
         init_cmd(cmd, pool, dev);
         hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &resolve_info);
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(vk_meta_resolve_calls == 0);
         assert(precomp_dispatches == 0);
         assert(agx2_compute_dispatches == pass_cases[i].layers);
         assert(last_meta_key_equals("hk-g17p-block-resolve-image-layout"));
         assert(last_dispatch_groups[0] == DIV_ROUND_UP(pass_cases[i].w, 32u));
         assert(last_dispatch_groups[1] == DIV_ROUND_UP(pass_cases[i].h, 32u));
         assert(last_dispatch_groups[2] == 1);
      }

      /* Fallbacks: unaligned sub-rect, overlapping multi-region, demoted
       * storage_decomp, and invalid AVERAGE on integer format. */
      struct hk_image src = {0}, dst = {0};
      for (unsigned j = 0; j < 2; ++j) {
         struct hk_image *img = j ? &dst : &src;
         img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
         img->vk.format = VK_FORMAT_R16G16B16A16_SFLOAT;
         img->vk.image_type = VK_IMAGE_TYPE_2D;
         img->vk.extent = (VkExtent3D){ 256, 256, 1 };
         img->vk.mip_levels = 1;
         img->vk.array_layers = 1;
         img->vk.samples = j ? VK_SAMPLE_COUNT_1_BIT : VK_SAMPLE_COUNT_4_BIT;
         img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         img->vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
         img->plane_count = 1;
         img->planes[0].layout = (struct ail_layout){
            .width_px = 256,
            .height_px = 256,
            .depth_px = 1,
            .levels = 1,
            .sample_count_sa = j ? 1 : 4,
            .tiling = AIL_TILING_GPU,
            .compressed = true,
            .format = PIPE_FORMAT_R16G16B16A16_FLOAT,
         };
         ail_make_miptree(&img->planes[0].layout);
         img->planes[0].addr = 0x40000000ull + (uint64_t)j * 0x40000000ull;
      }

      const VkImageResolve2 unaligned = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .dstOffset = { 16, 0, 0 },
         .extent = { 64, 64, 1 },
      };
      VkResolveImageInfo2 fb_info = {
         .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&dst),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &unaligned,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &fb_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_resolve_calls == 1);
      assert(agx2_compute_dispatches == 0);

      /* Demoted g17p_storage_decomp falls back. */
      VkImageResolve2 aligned = unaligned;
      aligned.dstOffset.x = 32;
      dst.g17p_storage_decomp = true;
      dst.g17p_storage_demoted = 1;
      fb_info.pRegions = &aligned;
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &fb_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_resolve_calls == 1);
      assert(agx2_compute_dispatches == 0);

      /* Overlapping multi-region falls back. */
      dst.g17p_storage_demoted = 0;
      VkImageResolve2 overlap[2] = { aligned, aligned };
      fb_info.regionCount = 2;
      fb_info.pRegions = overlap;
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &fb_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_resolve_calls == 2);
      assert(agx2_compute_dispatches == 0);

      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }

   /* Non-native-AGX3B chips (AGX2, Gen10) stay on graphics resolve. */
   const enum agx_chip other_chips[] = { AGX_CHIP_G14G, AGX_CHIP_G17S };
   for (unsigned c = 0; c < ARRAY_SIZE(other_chips); ++c) {
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = other_chips[c];
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR =
         stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base,
                          VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      struct hk_image src = {0}, dst = {0};
      for (unsigned j = 0; j < 2; ++j) {
         struct hk_image *img = j ? &dst : &src;
         img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
         img->vk.format = VK_FORMAT_R16G16B16A16_SFLOAT;
         img->vk.image_type = VK_IMAGE_TYPE_2D;
         img->vk.extent = (VkExtent3D){ 512, 512, 1 };
         img->vk.mip_levels = 1;
         img->vk.array_layers = 1;
         img->vk.samples = j ? VK_SAMPLE_COUNT_1_BIT : VK_SAMPLE_COUNT_4_BIT;
         img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         img->vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
         img->plane_count = 1;
         img->planes[0].layout = (struct ail_layout){
            .width_px = 512,
            .height_px = 512,
            .depth_px = 1,
            .levels = 1,
            .sample_count_sa = j ? 1 : 4,
            .tiling = AIL_TILING_GPU,
            .compressed = true,
            .policy = ail_layout_policy_for_descriptor_generation(
               agx_chip_descriptor_generation(other_chips[c])),
            .format = PIPE_FORMAT_R16G16B16A16_FLOAT,
         };
         ail_make_miptree(&img->planes[0].layout);
         img->planes[0].addr = 0x40000000ull + (uint64_t)j * 0x40000000ull;
      }

      const VkImageResolve2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .extent = { 512, 512, 1 },
      };
      const VkResolveImageInfo2 resolve_info = {
         .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&dst),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &resolve_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_resolve_calls == 1);
      assert(agx2_compute_dispatches == 0);

      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }
}

static void
test_g17p_block_blit_image(void)
{
   /* Verify blit region planner math (normal scale, DRS upscale, Y-flip,
    * reversed dst flip, sub-rect, and rejection of unaligned/invalid bounds). */
   {
      struct hk_blit_region_plan plan;

      /* 720p -> 1080p DRS upscale (non-exact height 1080 % 32 != 0). */
      const VkImageBlit2 drs_up = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .srcOffsets = { { 0, 0, 0 }, { 1280, 720, 1 } },
         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .dstOffsets = { { 0, 0, 0 }, { 1920, 1080, 1 } },
      };
      assert(hk_g17p_block_blit_plan_region(&drs_up, 1280, 720, 1920, 1080,
                                            &plan));
      assert(plan.dst_x0 == 0 && plan.dst_y0 == 0);
      assert(plan.width == 1920 && plan.height == 1080);
      assert(plan.x_off == 0.0f && plan.y_off == 0.0f);
      assert(plan.x_scale > 0.0f && plan.y_scale > 0.0f);

      /* Reversed dst Y (Y-flip) normalizes dst0 < dst1 and negates y_scale. */
      const VkImageBlit2 y_flip = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .srcOffsets = { { 0, 0, 0 }, { 512, 512, 1 } },
         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .dstOffsets = { { 0, 256, 0 }, { 256, 0, 1 } },
      };
      assert(hk_g17p_block_blit_plan_region(&y_flip, 512, 512, 256, 256,
                                            &plan));
      assert(plan.dst_x0 == 0 && plan.dst_y0 == 0);
      assert(plan.width == 256 && plan.height == 256);
      assert(plan.y_scale < 0.0f && plan.y_off == 1.0f);

      /* Unaligned sub-rect rejected. */
      VkImageBlit2 bad = drs_up;
      bad.dstOffsets[0].x = 16;
      bad.dstOffsets[1].x = 144;
      assert(!hk_g17p_block_blit_plan_region(&bad, 1280, 720, 1920, 1080,
                                             &plan));

      /* The same sub-rect is a valid region for blits without a tile rule. */
      assert(hk_blit_plan_region(&bad, 1280, 720, 1920, 1080, &plan));
      assert(plan.dst_x0 == 16 && plan.width == 128);

      /* 3D Z slice span rejected. */
      bad = y_flip;
      bad.dstOffsets[1].z = 2;
      assert(!hk_g17p_block_blit_plan_region(&bad, 512, 512, 256, 256, &plan));
   }

   const enum agx_chip chips[] = { AGX_CHIP_G17P, AGX_CHIP_G16G };
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = chips[c];
      pdev->dev.params.num_clusters_total = 1;
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
      pdev->queue_families[0].queue_flags =
         VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
      pdev->queue_families[0].queue_count = 1;
      pdev->queue_family_count = 1;

      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR =
         stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base,
                          VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      const struct {
         VkFormat src_fmt;
         VkFormat dst_fmt;
         uint32_t sw, sh, dw, dh, layers;
         bool src_linear;
         bool src_compressed;
         bool flip_y;
         VkFilter filter;
      } pass_cases[] = {
         /* DRS 720p -> 1080p HDR RGBA16F upscale. */
         { VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, 1280, 720, 1920, 1080, 1, false, true, false, VK_FILTER_LINEAR },
         /* Cross-format HDR -> sRGB downsample. */
         { VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R8G8B8A8_SRGB, 1920, 1080, 1280, 720, 1, false, true, false, VK_FILTER_LINEAR },
         /* B10G11R11_UFLOAT bloom downsample. */
         { VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1920, 1080, 960, 540, 1, false, true, false, VK_FILTER_LINEAR },
         /* A2B10G10R10_UNORM 1:1 blit. */
         { VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1920, 1080, 1920, 1080, 1, false, true, false, VK_FILTER_NEAREST },
         /* Y-flipped BGRA8_SRGB DRS present blit. */
         { VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB, 1440, 810, 1920, 1080, 1, false, true, true, VK_FILTER_LINEAR },
         /* Multi-layer 4-layer compressed array blit. */
         { VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_SFLOAT, 512, 512, 256, 256, 4, false, true, false, VK_FILTER_LINEAR },
         /* Linear source -> compressed destination blit. */
         { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB, 512, 512, 1024, 512, 1, true, false, false, VK_FILTER_LINEAR },
         /* Odd-dimension non-2x bloom downsample. */
         { VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, 1000, 563, 600, 337, 1, false, false, false, VK_FILTER_LINEAR },
      };

      for (unsigned i = 0; i < ARRAY_SIZE(pass_cases); ++i) {
         struct hk_image src = {0}, dst = {0};
         for (unsigned j = 0; j < 2; ++j) {
            struct hk_image *img = j ? &dst : &src;
            const VkFormat fmt =
               j ? pass_cases[i].dst_fmt : pass_cases[i].src_fmt;
            const uint32_t w = j ? pass_cases[i].dw : pass_cases[i].sw;
            const uint32_t h = j ? pass_cases[i].dh : pass_cases[i].sh;
            const bool lin = j ? false : pass_cases[i].src_linear;
            const bool comp = j ? true : pass_cases[i].src_compressed;
            img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
            img->vk.format = fmt;
            img->vk.image_type = VK_IMAGE_TYPE_2D;
            img->vk.extent = (VkExtent3D){ w, h, 1 };
            img->vk.mip_levels = 1;
            img->vk.array_layers = pass_cases[i].layers;
            img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
            img->vk.tiling =
               lin ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
            img->vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            img->plane_count = 1;
            img->planes[0].layout = (struct ail_layout){
               .width_px = w,
               .height_px = h,
               .depth_px = pass_cases[i].layers,
               .levels = 1,
               .sample_count_sa = 1,
               .tiling = lin ? AIL_TILING_LINEAR : AIL_TILING_GPU,
               .compressed = comp,
               .format = hk_format_to_pipe_format(fmt),
            };
            ail_make_miptree(&img->planes[0].layout);
            img->planes[0].addr =
               0x40000000ull + (uint64_t)j * 0x40000000ull;
         }
         assert(dst.planes[0].layout.compressed);

         const VkImageBlit2 region = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
            .srcSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .mipLevel = 0,
               .baseArrayLayer = 0,
               .layerCount = pass_cases[i].layers,
            },
            .srcOffsets = {
               { 0, 0, 0 },
               { (int32_t)pass_cases[i].sw, (int32_t)pass_cases[i].sh, 1 },
            },
            .dstSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .mipLevel = 0,
               .baseArrayLayer = 0,
               .layerCount = pass_cases[i].layers,
            },
            .dstOffsets = {
               { 0, pass_cases[i].flip_y ? (int32_t)pass_cases[i].dh : 0, 0 },
               { (int32_t)pass_cases[i].dw,
                 pass_cases[i].flip_y ? 0 : (int32_t)pass_cases[i].dh, 1 },
            },
         };
         const VkBlitImageInfo2 blit_info = {
            .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
            .srcImage = hk_image_to_handle(&src),
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = hk_image_to_handle(&dst),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &region,
            .filter = pass_cases[i].filter,
         };

         reset_counters();
         init_cmd(cmd, pool, dev);
         hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &blit_info);
         assert(cmd->vk.record_result == VK_SUCCESS);
         assert(vk_meta_blit_calls == 0);
         assert(precomp_dispatches == 0);
         assert(agx2_compute_dispatches == pass_cases[i].layers);
         assert(last_meta_key_equals(
            pass_cases[i].filter == VK_FILTER_LINEAR
               ? "hk-g17p-block-blit-image-layout-linear"
               : "hk-g17p-block-blit-image-layout-nearest"));
         assert(last_dispatch_groups[0] ==
                DIV_ROUND_UP(pass_cases[i].dw, 32u));
         assert(last_dispatch_groups[1] ==
                DIV_ROUND_UP(pass_cases[i].dh, 32u));
         assert(last_dispatch_groups[2] == 1);
      }

      /* Rejections under compute-only fail closed with zero compute dispatches:
       * unaligned sub-rect, demoted storage_decomp, overlapping multi-region,
       * integer format, and self-blit same-level same-layer. */
      dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_ONLY;
      struct hk_image src = {0}, dst = {0};
      for (unsigned j = 0; j < 2; ++j) {
         struct hk_image *img = j ? &dst : &src;
         img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
         img->vk.format = VK_FORMAT_R16G16B16A16_SFLOAT;
         img->vk.image_type = VK_IMAGE_TYPE_2D;
         img->vk.extent = (VkExtent3D){ 256, 256, 1 };
         img->vk.mip_levels = 1;
         img->vk.array_layers = 1;
         img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
         img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         img->vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
         img->plane_count = 1;
         img->planes[0].layout = (struct ail_layout){
            .width_px = 256,
            .height_px = 256,
            .depth_px = 1,
            .levels = 1,
            .sample_count_sa = 1,
            .tiling = AIL_TILING_GPU,
            .compressed = true,
            .format = PIPE_FORMAT_R16G16B16A16_FLOAT,
         };
         ail_make_miptree(&img->planes[0].layout);
         img->planes[0].addr = 0x40000000ull + (uint64_t)j * 0x40000000ull;
      }

      const VkImageBlit2 unaligned = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .srcOffsets = { { 0, 0, 0 }, { 128, 128, 1 } },
         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .dstOffsets = { { 16, 0, 0 }, { 144, 128, 1 } },
      };
      VkBlitImageInfo2 fb_info = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&dst),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &unaligned,
         .filter = VK_FILTER_LINEAR,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &fb_info);
      assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
      assert(agx2_compute_dispatches == 0);

      /* Demoted g17p_storage_decomp rejected. */
      VkImageBlit2 aligned = unaligned;
      aligned.dstOffsets[0].x = 32;
      aligned.dstOffsets[1].x = 160;
      dst.g17p_storage_decomp = true;
      dst.g17p_storage_demoted = 1;
      fb_info.pRegions = &aligned;
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &fb_info);
      assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
      assert(agx2_compute_dispatches == 0);

      /* Overlapping multi-region rejected. */
      dst.g17p_storage_demoted = 0;
      VkImageBlit2 overlap[2] = { aligned, aligned };
      fb_info.regionCount = 2;
      fb_info.pRegions = overlap;
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &fb_info);
      assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
      assert(agx2_compute_dispatches == 0);

      /* Self-blit same-level same-layer rejected. */
      fb_info.srcImage = hk_image_to_handle(&dst);
      fb_info.regionCount = 1;
      fb_info.pRegions = &aligned;
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &fb_info);
      assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
      assert(agx2_compute_dispatches == 0);

      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }

   /* Non-native-AGX3B chips stay on graphics for large scaled HDR blits (AGX2
    * for all of them, Gen10 above its pixel cap). */
   const enum agx_chip other_chips[] = { AGX_CHIP_G14G, AGX_CHIP_G17S };
   for (unsigned c = 0; c < ARRAY_SIZE(other_chips); ++c) {
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = other_chips[c];
      pdev->queue_families[0].queue_flags =
         VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
      pdev->queue_families[0].queue_count = 1;
      pdev->queue_family_count = 1;
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR =
         stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base,
                          VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      struct hk_image src = {0}, dst = {0};
      for (unsigned j = 0; j < 2; ++j) {
         struct hk_image *img = j ? &dst : &src;
         const uint32_t w = j ? 1920 : 1280;
         const uint32_t h = j ? 1080 : 720;
         img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
         img->vk.format = VK_FORMAT_R16G16B16A16_SFLOAT;
         img->vk.image_type = VK_IMAGE_TYPE_2D;
         img->vk.extent = (VkExtent3D){ w, h, 1 };
         img->vk.mip_levels = 1;
         img->vk.array_layers = 1;
         img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
         img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         img->vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
         img->plane_count = 1;
         img->planes[0].layout = (struct ail_layout){
            .width_px = w,
            .height_px = h,
            .depth_px = 1,
            .levels = 1,
            .sample_count_sa = 1,
            .tiling = AIL_TILING_GPU,
            .compressed = true,
            .policy = ail_layout_policy_for_descriptor_generation(
               agx_chip_descriptor_generation(other_chips[c])),
            .format = PIPE_FORMAT_R16G16B16A16_FLOAT,
         };
         ail_make_miptree(&img->planes[0].layout);
         img->planes[0].addr = 0x40000000ull + (uint64_t)j * 0x40000000ull;
      }

      const VkImageBlit2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .srcOffsets = { { 0, 0, 0 }, { 1280, 720, 1 } },
         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .dstOffsets = { { 0, 0, 0 }, { 1920, 1080, 1 } },
      };
      const VkBlitImageInfo2 blit_info = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(&src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(&dst),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
         .filter = VK_FILTER_LINEAR,
      };
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &blit_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_blit_calls == 1);
      assert(agx2_compute_dispatches == 0);

      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }
}

struct gen10_blit_test_image {
   VkFormat format;
   uint32_t width, height, levels, layers;
   bool compressed;
   bool linear;
};

static void
init_gen10_blit_image(struct hk_image *img, enum agx_chip chip, unsigned slot,
                      const struct gen10_blit_test_image *t)
{
   *img = (struct hk_image){0};
   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.format = t->format;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.extent = (VkExtent3D){ t->width, t->height, 1 };
   img->vk.mip_levels = t->levels;
   img->vk.array_layers = t->layers;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.tiling =
      t->linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
   img->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   img->vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   img->plane_count = 1;
   img->planes[0].layout = (struct ail_layout){
      .width_px = t->width,
      .height_px = t->height,
      .depth_px = t->layers,
      .levels = t->levels,
      .sample_count_sa = 1,
      .tiling = t->linear ? AIL_TILING_LINEAR : AIL_TILING_GPU,
      .compressed = t->compressed,
      .renderable = t->compressed,
      .policy = ail_layout_policy_for_descriptor_generation(
         agx_chip_descriptor_generation(chip)),
      .g18g = agx_chip_is_agx3d(chip),
      .format = hk_format_to_pipe_format(t->format),
   };
   ail_make_miptree(&img->planes[0].layout);
   assert(img->planes[0].layout.compressed == t->compressed);
   img->planes[0].addr = UINT64_C(0x40000000) * (slot + 1);
}

static void
gen10_blit(struct hk_cmd_buffer *cmd, struct hk_cmd_pool *pool,
           struct hk_device *dev, struct hk_image *src, struct hk_image *dst,
           const VkImageBlit2 *regions, uint32_t count, VkFilter filter)
{
   const VkBlitImageInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
      .srcImage = hk_image_to_handle(src),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = hk_image_to_handle(dst),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = count,
      .pRegions = regions,
      .filter = filter,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &info);
   assert(cmd->vk.record_result == VK_SUCCESS);
}

/* Scaled, flipped, filtered and format-converting blits on Gen10 write through
 * the compressed storage PBE from compute, up to the pixel count where the tile
 * renderer is faster. */
static void
test_agx3_gen10_blit_image(void)
{
   const enum agx_chip chips[] = { AGX_CHIP_G17G, AGX_CHIP_G17S,
                                   AGX_CHIP_G18G };
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = chip;
      pdev->dev.params.num_clusters_total = 1;
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
      pdev->queue_families[0].queue_flags =
         VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
      pdev->queue_families[0].queue_count = 1;
      pdev->queue_family_count = 1;

      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR =
         stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->vk.dispatch_table.CmdPipelineBarrier2 = stub_cmd_pipeline_barrier2;
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base,
                          VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      const VkFormat HDR = VK_FORMAT_R16G16B16A16_SFLOAT;
      const struct {
         struct gen10_blit_test_image src, dst;
         VkOffset2D s0, s1, d0, d1;
         VkFilter filter;
         uint32_t groups_x, groups_y;
      } cases[] = {
         /* Bloom chain step, the size rounded down. */
         { { HDR, 641, 361, 1, 1, true }, { HDR, 320, 180, 1, 1, true },
           { 0, 0 }, { 641, 361 }, { 0, 0 }, { 320, 180 }, VK_FILTER_LINEAR,
           20, 12 },
         /* Upscale with conversion to sRGB. */
         { { HDR, 320, 180, 1, 1, true },
           { VK_FORMAT_B8G8R8A8_SRGB, 480, 270, 1, 1, true },
           { 0, 0 }, { 320, 180 }, { 0, 0 }, { 480, 270 }, VK_FILTER_LINEAR,
           30, 17 },
         /* Flipped in both axes, into an unaligned rectangle: x 24..104 and
          * y 8..40 touch six by three blocks. */
         { { HDR, 256, 256, 1, 1, true },
           { VK_FORMAT_B10G11R11_UFLOAT_PACK32, 256, 256, 1, 1, true },
           { 0, 0 }, { 256, 256 }, { 104, 40 }, { 24, 8 }, VK_FILTER_NEAREST,
           6, 3 },
         /* Layers, and a destination without compression. */
         { { VK_FORMAT_R16G16_SFLOAT, 256, 256, 1, 3, true },
           { VK_FORMAT_R16G16_SFLOAT, 128, 128, 1, 3, false },
           { 0, 0 }, { 256, 256 }, { 0, 0 }, { 128, 128 }, VK_FILTER_LINEAR,
           8, 8 },
         /* Linear source. */
         { { VK_FORMAT_R8G8B8A8_UNORM, 128, 128, 1, 1, false, true },
           { VK_FORMAT_A2B10G10R10_UNORM_PACK32, 200, 100, 1, 1, true },
           { 0, 0 }, { 128, 128 }, { 0, 0 }, { 200, 100 }, VK_FILTER_LINEAR,
           13, 7 },
      };

      struct hk_image src, dst;
      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         init_gen10_blit_image(&src, chip, 0, &cases[i].src);
         init_gen10_blit_image(&dst, chip, 1, &cases[i].dst);
         const uint32_t layers = cases[i].src.layers;
         const VkImageBlit2 region = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers },
            .srcOffsets = { { cases[i].s0.x, cases[i].s0.y, 0 },
                            { cases[i].s1.x, cases[i].s1.y, 1 } },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers },
            .dstOffsets = { { cases[i].d0.x, cases[i].d0.y, 0 },
                            { cases[i].d1.x, cases[i].d1.y, 1 } },
         };
         gen10_blit(cmd, pool, dev, &src, &dst, &region, 1, cases[i].filter);
         assert(vk_meta_blit_calls == 0);
         assert(precomp_dispatches == 0);
         assert(agx2_compute_dispatches == layers);
         assert(stub_pipeline_barrier_calls == 0);
         assert(last_meta_key_equals(
            cases[i].filter == VK_FILTER_LINEAR
               ? "hk-agx3-gen10-blit-image-layout-linear"
               : "hk-agx3-gen10-blit-image-layout-nearest"));
         assert(last_dispatch_groups[0] == cases[i].groups_x);
         assert(last_dispatch_groups[1] == cases[i].groups_y);
         assert(last_dispatch_groups[2] == 1);
      }

      /* At the pixel cap of the tile renderer, one row more, and the same row
       * on a queue without a tile renderer. */
      const uint32_t cap = (uint32_t)hk_fs2cs_max_pixels(chip);
      const uint32_t cap_h = cap / 512;
      const struct gen10_blit_test_image big = { HDR, 1024, 2048, 1, 1, true };
      init_gen10_blit_image(&src, chip, 0, &big);
      init_gen10_blit_image(&dst, chip, 1, &big);
      VkImageBlit2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .srcOffsets = { { 0, 0, 0 }, { 1024, 2048, 1 } },
         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .dstOffsets = { { 0, 0, 0 }, { 512, (int32_t)cap_h, 1 } },
      };
      gen10_blit(cmd, pool, dev, &src, &dst, &region, 1, VK_FILTER_LINEAR);
      assert(vk_meta_blit_calls == 0 && agx2_compute_dispatches == 1);
      region.dstOffsets[1].y = (int32_t)cap_h + 1;
      gen10_blit(cmd, pool, dev, &src, &dst, &region, 1, VK_FILTER_LINEAR);
      assert(vk_meta_blit_calls == 1 && agx2_compute_dispatches == 0);
      pdev->queue_families[0].queue_flags =
         VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
      gen10_blit(cmd, pool, dev, &src, &dst, &region, 1, VK_FILTER_LINEAR);
      assert(vk_meta_blit_calls == 0 && agx2_compute_dispatches == 1);
      pdev->queue_families[0].queue_flags |= VK_QUEUE_GRAPHICS_BIT;

      /* Two regions in one 16x16 block need a barrier, two in different blocks
       * do not. */
      VkImageBlit2 pair[2] = { region, region };
      pair[0].dstOffsets[0] = (VkOffset3D){ 0, 0, 0 };
      pair[0].dstOffsets[1] = (VkOffset3D){ 40, 32, 1 };
      pair[1].dstOffsets[0] = (VkOffset3D){ 40, 0, 0 };
      pair[1].dstOffsets[1] = (VkOffset3D){ 80, 32, 1 };
      gen10_blit(cmd, pool, dev, &src, &dst, pair, 2, VK_FILTER_LINEAR);
      assert(vk_meta_blit_calls == 0 && agx2_compute_dispatches == 2);
      assert(stub_pipeline_barrier_calls == 1);
      pair[1].dstOffsets[0].x = 48;
      gen10_blit(cmd, pool, dev, &src, &dst, pair, 2, VK_FILTER_LINEAR);
      assert(vk_meta_blit_calls == 0 && agx2_compute_dispatches == 2);
      assert(stub_pipeline_barrier_calls == 0);

      /* Another image on the same memory keeps the graphics path. */
      dst.has_va_alias = 1;
      gen10_blit(cmd, pool, dev, &src, &dst, pair, 2, VK_FILTER_LINEAR);
      assert(vk_meta_blit_calls == 1 && agx2_compute_dispatches == 0);
      dst.has_va_alias = 0;

      /* HDR mipmaps within one image. Each level reads the one above it. Both
       * levels in one command would read what the other region writes. */
      const struct gen10_blit_test_image chain = { HDR, 512, 512, 4, 1, true };
      init_gen10_blit_image(&dst, chip, 1, &chain);
      VkImageBlit2 mips[2];
      for (unsigned l = 0; l < 2; ++l) {
         mips[l] = (VkImageBlit2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1 },
            .srcOffsets = { { 0, 0, 0 }, { 512 >> l, 512 >> l, 1 } },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, l + 1, 0, 1 },
            .dstOffsets = { { 0, 0, 0 }, { 256 >> l, 256 >> l, 1 } },
         };
         gen10_blit(cmd, pool, dev, &dst, &dst, &mips[l], 1, VK_FILTER_LINEAR);
         assert(vk_meta_blit_calls == 0 && agx2_compute_dispatches == 1);
      }
      gen10_blit(cmd, pool, dev, &dst, &dst, mips, 2, VK_FILTER_LINEAR);
      assert(vk_meta_blit_calls == 1 && agx2_compute_dispatches == 0);

      /* Integer blits keep the graphics path. */
      const struct gen10_blit_test_image integer = { VK_FORMAT_R16G16_UINT, 256,
                                                     256, 1, 1, true };
      init_gen10_blit_image(&src, chip, 0, &integer);
      init_gen10_blit_image(&dst, chip, 1, &integer);
      region.srcOffsets[1] = (VkOffset3D){ 256, 256, 1 };
      region.dstOffsets[1] = (VkOffset3D){ 100, 100, 1 };
      gen10_blit(cmd, pool, dev, &src, &dst, &region, 1, VK_FILTER_NEAREST);
      assert(vk_meta_blit_calls == 1 && agx2_compute_dispatches == 0);

      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&cmd->vk.base);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }
}

int
main(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G14G,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i)
      test_chip(chips[i]);

   test_large_image_clears_and_host_copies(AGX_CHIP_G14G, AGX_BARRIER_OVERLAP,
                                           false);
   test_large_image_clears_and_host_copies(AGX_CHIP_G17P, AGX_BARRIER_OVERLAP,
                                           true);
   test_large_image_clears_and_host_copies(AGX_CHIP_G17S, AGX_BARRIER_OVERLAP,
                                           false);
   test_large_image_clears_and_host_copies(AGX_CHIP_G18G, AGX_BARRIER_OVERLAP,
                                           false);
   test_fill_uint4_vectorized_64b_tails();
   test_zero_init_compressed_transition(AGX_CHIP_G14G);
   test_zero_init_compressed_transition(AGX_CHIP_G17P);
   test_zero_init_compressed_transition(AGX_CHIP_G17S);
   test_copy_image_3d_dispatch(AGX_CHIP_G17P);
   test_g15_legacy_msaa_color_to_stencil_copy(false);
   test_g15_legacy_msaa_color_to_stencil_copy(true);
   test_compressed_tiled_upload(AGX_CHIP_G17P);
   test_compressed_tiled_upload(AGX_CHIP_G17S);
   test_agx3_unaligned_buffer_offset_compat(AGX_CHIP_G17P);
   test_agx3_unaligned_buffer_offset_compat(AGX_CHIP_G17S);
   test_agx3_unaligned_buffer_offset_compat(AGX_CHIP_G18G);

   test_m5_compressed_copy_avoids_raw_cdm();
   test_gen10_compressed_compute_upload_and_blit();
   test_large_compressed_copy_uses_tile_pass();
   test_g17p_block_copy_image();
   test_g17p_block_resolve_image();
   test_g17p_block_blit_image();
   test_agx3_gen10_blit_image();
   test_gen10_compressed_transfer_pixel_crossover();
   test_explicit_barriers_blit_and_resolve();
   test_explicit_barriers_agx2_copy_and_fill();
   test_explicit_barriers_r11_compressed_copies();
   test_clear_image_rect_subrect();

   /* Verify <8-core G17P (e.g. 5-core A18 Pro / J700) takes PBE write-bypass
    * for >= 32 MiB copies onto GPU-cached drm/aurora destinations while
    * preserving the compute-store path for uncached, drm/asahi, sparse, small,
    * unaligned, or overlapping copies, and >=8-core chips stay unchanged. */
   {
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = AGX_CHIP_G17P;
      pdev->vk.properties.maxTexelBufferElements =
         AGX_TEXTURE_BUFFER_MAX_SIZE - AGX_TEXTURE_BUFFER_WIDTH;
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 0x7fffffff;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;

      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->vk.dispatch_table.CreateBufferView = stub_create_buffer_view;
      dev->vk.dispatch_table.DestroyBufferView = stub_destroy_buffer_view;
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      struct agx_aurora_v2_state v2 = {0};
      struct agx_va dummy_va = { .addr = 0x50000000ull };
      const uint64_t copy_64m = 64ull << 20;
      const uint64_t copy_16m = 16ull << 20;

      const struct {
         uint32_t core_mask;
         bool aurora_v2;
         bool dst_gpu_cached;
         bool dst_sparse;
         uint64_t src_addr;
         uint64_t dst_addr;
         uint64_t dst_offset;
         uint64_t size;
         bool expect_pbe;
      } cases[] = {
         /* 5-core G17P + drm/aurora + GPU-cached dst -> PBE bypass. */
         { 0x1f, true,  true,  false, 0x40000000ull, 0x50000000ull, 0, copy_64m, true  },
         /* 5-core G17P + drm/aurora + uncached dst -> compute store. */
         { 0x1f, true,  false, false, 0x40000000ull, 0x50000000ull, 0, copy_64m, false },
         /* 5-core G17P + drm/asahi (no aurora_v2) -> compute store. */
         { 0x1f, false, true,  false, 0x40000000ull, 0x50000000ull, 0, copy_64m, false },
         /* 5-core G17P + sparse dst (va != NULL) -> compute store. */
         { 0x1f, true,  true,  true,  0x40000000ull, 0x50000000ull, 0, copy_64m, false },
         /* 5-core G17P + <32 MiB copy -> compute store. */
         { 0x1f, true,  true,  false, 0x40000000ull, 0x50000000ull, 0, copy_16m, false },
         /* 5-core G17P + unaligned dst offset -> compute store. */
         { 0x1f, true,  true,  false, 0x40000000ull, 0x50000000ull, 4, copy_64m, false },
         /* 5-core G17P + overlapping src/dst -> compute store. */
         { 0x1f, true,  true,  false, 0x50000000ull, 0x52000000ull, 0, copy_64m, false },
         /* 10-core G17P + drm/asahi + uncached dst -> PBE bypass unchanged. */
         { 0x3ff, false, false, false, 0x40000000ull, 0x50000000ull, 0, copy_64m, true },
      };

      unsigned pbe_seen = 0;
      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         dev->dev.params.num_clusters_total = 1;
         dev->dev.params.core_masks[0] = cases[i].core_mask;
         dev->dev.aurora_v2 = cases[i].aurora_v2 ? &v2 : NULL;

         struct hk_buffer src = {0}, dst = {0};
         vk_object_base_init(&dev->vk, &src.vk.base, VK_OBJECT_TYPE_BUFFER);
         vk_object_base_init(&dev->vk, &dst.vk.base, VK_OBJECT_TYPE_BUFFER);
         src.vk.size = cases[i].size + 16;
         src.vk.device_address = cases[i].src_addr;
         dst.vk.size = cases[i].size + cases[i].dst_offset + 16;
         dst.vk.device_address = cases[i].dst_addr;
         struct hk_device_memory slab = {
            .vk.size = 512ull << 20, .cover_notes = true,
         };
         simple_mtx_init(&slab.shader_reach.lock, mtx_plain);
         src.va_bind_mem = dst.va_bind_mem = &slab;
         dst.va_bind_lo = cases[i].dst_addr - cases[i].src_addr;
         dst.gpu_cached = cases[i].dst_gpu_cached;
         if (cases[i].dst_sparse)
            dst.va = &dummy_va;

         VkBufferCopy2 region = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
            .srcOffset = 0,
            .dstOffset = cases[i].dst_offset,
            .size = cases[i].size,
         };
         VkCopyBufferInfo2 copy_info = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
            .srcBuffer = hk_buffer_to_handle(&src),
            .dstBuffer = hk_buffer_to_handle(&dst),
            .regionCount = 1,
            .pRegions = &region,
         };

         reset_counters();
         init_cmd(cmd, pool, dev);
         vk_meta_object_list_init(&cmd->vk.meta_objects);
         hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(cmd), &copy_info);
         uint64_t lo = dst.va_bind_lo + region.dstOffset;
         assert(!hk_cover_range_miss(&slab, 0, lo));
         assert(!strcmp(hk_cover_range_miss(&slab, lo - 1, 2), "gpu_written(copy)"));
         assert(hk_cover_range_miss(&slab, lo + region.size - 1, 2));
         assert(!hk_cover_range_miss(&slab, lo + region.size, 16));
         util_dynarray_fini(&slab.cover_writes);
         simple_mtx_destroy(&slab.shader_reach.lock);
         assert(cmd->vk.record_result == VK_SUCCESS);

         if (cases[i].expect_pbe) {
            assert(pbe_buffer_view_calls == 1);
            assert(agx2_compute_dispatches == 1);
            assert(precomp_dispatches == 0);
            assert(last_dispatch_groups[0] ==
                   DIV_ROUND_UP((uint32_t)(cases[i].size / 16), 256u));
            assert(last_push_size == 16);
            uint32_t reverse = 0;
            memcpy(&reverse, last_push_bytes + 12, sizeof(reverse));
            assert(reverse == ((pbe_seen + 1u) & 1u));
            pbe_seen++;
         } else {
            assert(pbe_buffer_view_calls == 0);
            assert(agx2_compute_dispatches == 0);
            assert(precomp_dispatches == 1);
         }

         vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);
         free(cmd->copy_regions);
         vk_object_base_finish(&src.vk.base);
         vk_object_base_finish(&dst.vk.base);
         vk_object_base_finish(&cmd->vk.base);
      }

      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }

   /* Real end-to-end tests for hk_clear_image_ex() (libagx_fill_uint4 path)
    * and hk_CmdCopyBufferToImage2() (bit-exact B10G11R11 path) on identical
    * ALIAS_BIT compressed storage-RT siblings. */
   {
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(pdev && dev && pool && cmd);

      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;
      pdev->dev.chip = AGX_CHIP_G17P;
      pdev->queue_families[0].queue_flags =
         VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
      pdev->queue_families[0].queue_count = 1;
      pdev->queue_family_count = 1;
      pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
      pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
      dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushDescriptorSetKHR =
         stub_cmd_push_descriptor_set;
      dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
      dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      vk_object_base_init(&dev->vk, &pool->vk.base,
                          VK_OBJECT_TYPE_COMMAND_POOL);
      hk_g17p_storage_decomp_device_init(dev, AGX_CHIP_G17P);
      assert(hk_device_init_meta(dev) == VK_SUCCESS);

      struct hk_g17p_storage_dev_state *dev_st = &dev->g17p_storage_decomp;
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      /* 1. Real hk_clear_image_ex() uncompressed fill (libagx_fill_uint4) on
       * pinned-demoted identical sibling J preserves I's uncomp_mips bit 0 and
       * keeps I's disjoint dirty mip 1. */
      {
         struct hk_device_memory heap = {0};
         struct hk_image img_i = {0}, img_j = {0};
         for (unsigned k = 0; k < 2; ++k) {
            struct hk_image *im = k ? &img_j : &img_i;
            im->vk.base.type = VK_OBJECT_TYPE_IMAGE;
            im->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
            im->vk.image_type = VK_IMAGE_TYPE_2D;
            im->vk.extent = (VkExtent3D){ 128, 128, 1 };
            im->vk.mip_levels = 2;
            im->vk.array_layers = 1;
            im->vk.samples = VK_SAMPLE_COUNT_1_BIT;
            im->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
            im->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
            im->vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
            im->vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_STORAGE_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            im->plane_count = 1;
            im->g17p_storage_decomp = true;
            im->planes[0].layout = (struct ail_layout){
               .width_px = 128,
               .height_px = 128,
               .depth_px = 1,
               .levels = 2,
               .sample_count_sa = 1,
               .tiling = AIL_TILING_GPU,
               .compressed = true,
               .renderable = true,
               .policy = AIL_LAYOUT_POLICY_LEGACY,
               .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            };
            ail_make_miptree(&im->planes[0].layout);
            im->planes[0].mem = &heap;
            im->planes[0].bo_offset_B = 0;
            im->planes[0].addr = UINT64_C(0x5000000000);
            p_atomic_inc(&dev_st->stats.admitted);
         }
         const uint64_t sz = img_i.planes[0].layout.size_B;
         hk_g17p_storage_note_image_bind_ex(dev, &heap, &img_i, 0, sz, true);
         hk_g17p_storage_note_image_bind_ex(dev, &heap, &img_j, 0, sz, true);

         init_cmd(cmd, pool, dev);
         hk_g17p_storage_cmd_init(&cmd->g17p_storage);
         hk_g17p_storage_cmd_mark_clean(cmd, &img_i, 0, 2, 0, 1);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd->g17p_storage, &prep);
         hk_g17p_storage_cmd_reset(&cmd->g17p_storage);
         hk_g17p_storage_cmd_mark_dirty_ex(cmd, &img_i, 1, 1, 0, 1, false);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd->g17p_storage, &prep);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         assert(__atomic_load_n(&img_j.g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         reset_counters();
         hk_g17p_storage_cmd_reset(&cmd->g17p_storage);
         const uint32_t clear_val[4] = { 0, 0, 0, 0 };
         const VkImageSubresourceRange rng = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
         };
         hk_clear_image_ex(cmd, &img_j, PIPE_FORMAT_NONE, clear_val, &rng,
                           true, false);
         assert(precomp_dispatches >= 1);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd->g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         {
            ASSERTED struct hk_g17p_storage_dirty_entry *rem =
               dev_st->dirty.data;
            assert(rem->image == &img_i && rem->base_mip == 1 &&
                   rem->mip_count == 1);
         }
         assert(__atomic_load_n(&img_i.g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);
         assert(__atomic_load_n(&img_j.g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         hk_g17p_storage_cmd_fini(&cmd->g17p_storage);
         hk_g17p_storage_dev_forget_memory(dev, &heap);
         vk_object_base_finish(&cmd->vk.base);
      }

      /* 2. Real hk_CmdCopyBufferToImage2() bit-exact B10G11R11 full-mip and
       * partial-rect uploads on identical siblings I and J. */
      {
         struct hk_device_memory heap = {0};
         struct hk_image img_i = {0}, img_j = {0};
         for (unsigned k = 0; k < 2; ++k) {
            struct hk_image *im = k ? &img_j : &img_i;
            im->vk.base.type = VK_OBJECT_TYPE_IMAGE;
            im->vk.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
            im->vk.image_type = VK_IMAGE_TYPE_2D;
            im->vk.extent = (VkExtent3D){ 128, 128, 1 };
            im->vk.mip_levels = 2;
            im->vk.array_layers = 1;
            im->vk.samples = VK_SAMPLE_COUNT_1_BIT;
            im->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
            im->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
            im->vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
            im->vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_STORAGE_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            im->plane_count = 1;
            im->g17p_storage_decomp = true;
            im->planes[0].layout = (struct ail_layout){
               .width_px = 128,
               .height_px = 128,
               .depth_px = 1,
               .levels = 2,
               .sample_count_sa = 1,
               .tiling = AIL_TILING_GPU,
               .compressed = true,
               .renderable = true,
               .policy = AIL_LAYOUT_POLICY_LEGACY,
               .format = PIPE_FORMAT_R11G11B10_FLOAT,
            };
            ail_make_miptree(&im->planes[0].layout);
            im->planes[0].mem = &heap;
            im->planes[0].bo_offset_B = 0;
            im->planes[0].addr = UINT64_C(0x5100000000);
            p_atomic_inc(&dev_st->stats.admitted);
         }
         const uint64_t sz = img_i.planes[0].layout.size_B;
         hk_g17p_storage_note_image_bind_ex(dev, &heap, &img_i, 0, sz, true);
         hk_g17p_storage_note_image_bind_ex(dev, &heap, &img_j, 0, sz, true);

         struct hk_buffer src_buf = {0};
         vk_object_base_init(&dev->vk, &src_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
         src_buf.vk.size = 128 * 128 * 4;
         src_buf.vk.device_address = UINT64_C(0x5200000000);

         init_cmd(cmd, pool, dev);
         hk_g17p_storage_cmd_init(&cmd->g17p_storage);
         vk_meta_object_list_init(&cmd->vk.meta_objects);

         /* I dirty on mips 0..1 -> full-mip R11 upload on J mip 0 cleans I mip
          * 0, keeps I mip 1 dirty, and sets uncomp_mips bit 0 on both. */
         hk_g17p_storage_cmd_mark_dirty_ex(cmd, &img_i, 0, 2, 0, 1, false);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd->g17p_storage, &prep);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);

         reset_counters();
         hk_g17p_storage_cmd_reset(&cmd->g17p_storage);
         const VkBufferImageCopy2 full_reg = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = 0,
            .bufferRowLength = 128,
            .bufferImageHeight = 128,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageOffset = { 0, 0, 0 },
            .imageExtent = { 128, 128, 1 },
         };
         const VkCopyBufferToImageInfo2 b2i = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
            .srcBuffer = hk_buffer_to_handle(&src_buf),
            .dstImage = hk_image_to_handle(&img_j),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &full_reg,
         };
         hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i);
         assert(cmd->vk.record_result == VK_SUCCESS);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd->g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         {
            ASSERTED struct hk_g17p_storage_dirty_entry *rem =
               dev_st->dirty.data;
            assert(rem->image == &img_i && rem->base_mip == 1 &&
                   rem->mip_count == 1);
         }
         assert(__atomic_load_n(&img_i.g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);
         assert(__atomic_load_n(&img_j.g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         /* Partial-rect R11 upload on mip 1 (still dirty) must keep mip 1
          * dirty on I and preserve uncomp_mips bit 0 on both! */
         hk_g17p_storage_cmd_reset(&cmd->g17p_storage);
         const VkBufferImageCopy2 part_reg = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .bufferOffset = 0,
            .bufferRowLength = 32,
            .bufferImageHeight = 32,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1 },
            .imageOffset = { 0, 0, 0 },
            .imageExtent = { 32, 32, 1 },
         };
         const VkCopyBufferToImageInfo2 b2i_part = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
            .srcBuffer = hk_buffer_to_handle(&src_buf),
            .dstImage = hk_image_to_handle(&img_j),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &part_reg,
         };
         hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_part);
         assert(cmd->vk.record_result == VK_SUCCESS);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd->g17p_storage, &prep);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         {
            ASSERTED struct hk_g17p_storage_dirty_entry *rem =
               dev_st->dirty.data;
            assert(rem->image == &img_i && rem->base_mip == 1 &&
                   rem->mip_count == 1);
         }
         assert(__atomic_load_n(&img_i.g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);
         assert(__atomic_load_n(&img_j.g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         vk_meta_object_list_finish(&dev->vk, &cmd->vk.meta_objects);
         hk_g17p_storage_cmd_fini(&cmd->g17p_storage);
         hk_g17p_storage_dev_forget_memory(dev, &heap);
         vk_object_base_finish(&src_buf.vk.base);
         vk_object_base_finish(&cmd->vk.base);
      }

      util_dynarray_fini(&prep);
      hk_g17p_storage_decomp_device_finish(dev);
      vk_meta_device_finish(&dev->vk, &dev->meta);
      vk_object_base_finish(&pool->vk.base);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(cmd);
      free(pool);
      free(dev);
      free(pdev);
   }

   return 0;
}
