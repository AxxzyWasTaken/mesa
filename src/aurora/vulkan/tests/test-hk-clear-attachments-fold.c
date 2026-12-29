/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU-only test: verify that full-renderArea colour vkCmdClearAttachments()
 * before the first draw folds cleanly into VK_ATTACHMENT_LOAD_OP_CLEAR on the
 * pass's background program (enabling FS2CS lowering of a following quad draw
 * on compressed LOAD_OP_LOAD targets) while failing closed on every unsafe
 * precondition. */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_bg_eot.h"
#include "agx_tilebuffer.h"
#include "drm-uapi/asahi_drm.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_fs2cs.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "nir_builder.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_meta.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
};

static struct fake_bo g_bos[64];
static unsigned g_bo_count;
static unsigned g_meta_clear_calls;
static unsigned g_fs2cs_flush_calls;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
void __wrap_vk_meta_clear_attachments(
   struct vk_command_buffer *cmd, struct vk_meta_device *meta,
   const struct vk_meta_rendering_info *render, uint32_t attachment_count,
   const VkClearAttachment *attachments, uint32_t rect_count,
   const VkClearRect *rects);
void __wrap_hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd);

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)align;
   (void)flags;
   (void)label;
   CHECK(g_bo_count < ARRAY_SIZE(g_bos) && size < 0x100000);
   struct fake_bo *fake = &g_bos[g_bo_count++];
   fake->va = (struct agx_va){
      .addr = dev->shader_base + (uint64_t)g_bo_count * 0x100000,
      .size_B = size,
   };
   fake->bo = (struct agx_bo){
      .dev = dev,
      .va = &fake->va,
      .size = size,
      ._map = calloc(1, size),
      .refcnt = 2,
   };
   CHECK(fake->bo._map != NULL);
   return &fake->bo;
}

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return __wrap_agx_bo_create(&dev->dev, size, 0, 0, NULL);
}

void
__wrap_vk_meta_clear_attachments(struct vk_command_buffer *vk_cmd,
                                 struct vk_meta_device *meta,
                                 const struct vk_meta_rendering_info *render,
                                 uint32_t attachment_count,
                                 const VkClearAttachment *attachments,
                                 uint32_t rect_count, const VkClearRect *rects)
{
   (void)vk_cmd;
   (void)meta;
   (void)render;
   (void)attachment_count;
   (void)attachments;
   (void)rect_count;
   (void)rects;
   g_meta_clear_calls++;
}

void
__wrap_hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd)
{
   g_fs2cs_flush_calls++;
   cmd->state.fs2cs.pending = false;
   cmd->state.fs2cs.pending_clear = false;
}

struct clear_fold_fixture {
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   struct hk_cmd_pool *pool;
   struct hk_cmd_buffer *cmd;
   struct hk_cs *cs;
   struct hk_image *imgs[2];
   struct hk_image_view *views[2];
   struct hk_image *depth_img;
   struct hk_image_view *depth_view;
   struct hk_api_shader *vs_api;
   struct hk_api_shader *fs_api;
   nir_shader *vs_nir;
   nir_shader *fs_nir;
};

static void
fixture_init_image(struct hk_image *img, struct hk_image_view *view,
                   VkFormat fmt, uint32_t w, uint32_t h, bool compressed,
                   uint64_t base_addr)
{
   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = fmt;
   img->vk.extent = (VkExtent3D){w, h, 1};
   img->vk.mip_levels = 1;
   img->vk.array_layers = 1;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   img->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   img->plane_count = 1;
   img->planes[0].addr = base_addr;
   img->planes[0].layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .format = hk_format_to_pipe_format(fmt),
      .compressed = compressed,
      .renderable = true,
      .policy = AIL_LAYOUT_POLICY_LEGACY,
   };
   ail_make_miptree(&img->planes[0].layout);

   view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view->vk.image = &img->vk;
   view->vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   view->vk.format = fmt;
   view->vk.view_format = fmt;
   view->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view->vk.swizzle = (VkComponentMapping){
      .r = VK_COMPONENT_SWIZZLE_R,
      .g = VK_COMPONENT_SWIZZLE_G,
      .b = VK_COMPONENT_SWIZZLE_B,
      .a = VK_COMPONENT_SWIZZLE_A,
   };
   view->vk.base_mip_level = 0;
   view->vk.level_count = 1;
   view->vk.base_array_layer = 0;
   view->vk.layer_count = 1;
   view->plane_count = 1;
   view->planes[0].image_plane = 0;
   view->planes[0].eot_pbe_valid = true;
}

static void
fixture_init(struct clear_fold_fixture *f, enum agx_chip chip,
             uint64_t features, uint32_t rt_count, VkFormat fmt0, VkFormat fmt1,
             bool compressed)
{
   memset(f, 0, sizeof(*f));
   f->instance = calloc(1, sizeof(*f->instance));
   f->pdev = calloc(1, sizeof(*f->pdev));
   f->dev = calloc(1, sizeof(*f->dev));
   f->pool = calloc(1, sizeof(*f->pool));
   f->cmd = calloc(1, sizeof(*f->cmd));
   f->cs = calloc(1, sizeof(*f->cs));
   f->depth_img = calloc(1, sizeof(*f->depth_img));
   f->depth_view = calloc(1, sizeof(*f->depth_view));
   f->vs_api = calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   f->fs_api = calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   CHECK(f->instance && f->pdev && f->dev && f->pool && f->cmd && f->cs &&
         f->depth_img && f->depth_view && f->vs_api && f->fs_api);

   list_inithead(&f->instance->vk.debug_utils.callbacks);
   list_inithead(&f->instance->vk.debug_utils.instance_callbacks);
   mtx_init(&f->instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   f->pdev->vk.instance = &f->instance->vk;
   f->pdev->dev.chip = chip;
   f->pdev->dev.params.features = features;
   f->pdev->dev.shader_base = UINT64_C(0x100000000);
   f->pdev->dev.params.num_clusters_total = 1;
   f->pdev->dev.params.num_cores_per_cluster = 10;

   f->dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev->vk.base.device = &f->dev->vk;
   f->dev->vk.physical = &f->pdev->vk;
   f->dev->vk.alloc = *vk_default_allocator();
   f->dev->dev = f->pdev->dev;
   agx_bg_eot_init(&f->dev->bg_eot, &f->dev->dev);
   f->dev->rodata.bo = __wrap_agx_bo_create(&f->dev->dev, 4096, 0, 0, NULL);

   f->pool->vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool->vk.base.device = &f->dev->vk;

   f->cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd->vk.base.device = &f->dev->vk;
   f->cmd->vk.pool = &f->pool->vk;
   f->cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   f->cmd->vk.dynamic_graphics_state.vi = &f->cmd->state.gfx._dynamic_vi;
   f->cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd->state.gfx._dynamic_sl;
   list_inithead(&f->cmd->control_streams);

   struct agx_bo *ioto = __wrap_agx_bo_create(&f->dev->dev, 65536, 0, 0, NULL);
   f->cmd->ioto = (struct hk_ioto_arena){
      .bo = ioto,
      .map = ioto->_map,
      .base = ioto->va->addr,
      .capacity = ioto->size,
   };
   struct agx_bo *usc = __wrap_agx_bo_create(&f->dev->dev, 65536, 0, 0, NULL);
   f->cmd->uploader.usc = (struct hk_uploader){
      .map = usc->_map,
      .base = usc->va->addr,
      .capacity = usc->size,
      .cpu_cached = true,
   };
   struct agx_bo *data = __wrap_agx_bo_create(&f->dev->dev, 65536, 0, 0, NULL);
   f->cmd->uploader.main = (struct hk_uploader){
      .map = data->_map,
      .base = data->va->addr,
      .capacity = data->size,
      .cpu_cached = true,
   };

   const VkFormat fmts[2] = {fmt0, fmt1};
   enum pipe_format pfmts[2];
   for (uint32_t i = 0; i < rt_count; ++i) {
      f->imgs[i] = calloc(1, sizeof(*f->imgs[i]));
      f->views[i] = calloc(1, sizeof(*f->views[i]));
      CHECK(f->imgs[i] && f->views[i]);
      fixture_init_image(f->imgs[i], f->views[i], fmts[i], 64, 64, compressed,
                         UINT64_C(0x200000000) + (uint64_t)i * 0x100000);
      pfmts[i] = hk_format_to_pipe_format(fmts[i]);
   }

   f->depth_img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   f->depth_img->vk.image_type = VK_IMAGE_TYPE_2D;
   f->depth_img->vk.format = VK_FORMAT_D32_SFLOAT;
   f->depth_img->vk.extent = (VkExtent3D){64, 64, 1};
   f->depth_img->vk.mip_levels = 1;
   f->depth_img->vk.array_layers = 1;
   f->depth_img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   f->depth_img->vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
   f->depth_view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   f->depth_view->vk.image = &f->depth_img->vk;
   f->depth_view->vk.format = VK_FORMAT_D32_SFLOAT;
   f->depth_view->vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;

   f->cs->type = HK_CS_VDM;
   f->cs->g17p_pass_begins = true;
   f->cs->cr.bg.main.usc = UINT64_C(0x11110000);
   f->cs->intra_pack_has_first = true;
   f->cs->intra_pack.first_pass.color_count = rt_count;

   f->cmd->used_gfx = true;
   f->cmd->sync.in_pass = true;
   f->cmd->sync.pass_vdm = f->cs;
   f->cmd->current_cs.gfx = f->cs;
   f->cmd->render_pack.head = true;
   f->cmd->render_pack.head_ended = false;
   f->cmd->render_pack.head_pass.color_count = rt_count;

   struct hk_rendering_state *render = &f->cmd->state.gfx.render;
   render->area = (VkRect2D){{0, 0}, {64, 64}};
   render->cr.width = 64;
   render->cr.height = 64;
   render->cr.layers = 1;
   render->cr.whole_attachments = true;
   render->cr.bg.main.usc = UINT64_C(0x11110000);
   render->layer_count = 1;
   render->color_att_count = rt_count;
   render->active_color_mask = BITFIELD_MASK(rt_count);
   render->zls_first_cs = f->cs;
   render->copy_1to1.valid = true;
   render->tilebuffer =
      agx_build_tilebuffer_layout(pfmts, rt_count, 1, false);
   for (uint32_t i = 0; i < rt_count; ++i) {
      render->color_att[i] = (struct hk_attachment){
         .iview = f->views[i],
         .vk_format = fmts[i],
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .undef_load = true,
      };
      f->cs->intra_pack.first_pass.att[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      f->cmd->render_pack.head_pass.att[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   }

   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "clear_fold_vs");
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "clear_fold_fs");
   f->vs_nir = vb.shader;
   f->fs_nir = fb.shader;

   f->vs_api->vk.stage = MESA_SHADER_VERTEX;
   f->vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir = f->vs_nir;
   f->vs_api->variants[HK_VS_VARIANT_HW].fs2cs_id = 1;

   f->fs_api->vk.stage = MESA_SHADER_FRAGMENT;
   f->fs_api->variants[0].fs2cs_nir = f->fs_nir;
   f->fs_api->variants[0].fs2cs_id = 2;
   f->fs_api->variants[0].b.info.nr_gprs = 16;
   f->fs_api->variants[0].info.fs.epilog_key.loc_written =
      BITFIELD_MASK(rt_count);

   f->cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = f->vs_api;
   f->cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f->fs_api;
   f->cmd->state.gfx.direct_draw_fast.valid = true;

   struct vk_dynamic_graphics_state *dyn = &f->cmd->vk.dynamic_graphics_state;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
   dyn->rs.conservative_mode =
      VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
   dyn->vp.viewport_count = 1;
   dyn->vp.scissor_count = 1;
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
   dyn->vp.scissors[0] = render->area;
   dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
   dyn->ms.sample_mask = 1;
   dyn->cb.color_write_enables = BITFIELD_MASK(rt_count);
   for (uint32_t i = 0; i < rt_count; ++i) {
      dyn->cal.color_map[i] = i;
      dyn->cb.attachments[i].write_mask = 0xf;
   }
}

static void
fixture_destroy(struct clear_fold_fixture *f)
{
   agx_bg_eot_cleanup(&f->dev->bg_eot);
   for (uint32_t i = 0; i < 2; ++i) {
      free(f->imgs[i]);
      free(f->views[i]);
   }
   free(f->depth_img);
   free(f->depth_view);
   ralloc_free(f->vs_nir);
   ralloc_free(f->fs_nir);
   free(f->vs_api);
   free(f->fs_api);
   free(f->cs);
   free(f->cmd);
   free(f->pool);
   free(f->dev);
   free(f->pdev);
   mtx_destroy(&f->instance->vk.debug_utils.callbacks_mutex);
   free(f->instance);
   while (g_bo_count)
      free(g_bos[--g_bo_count].bo._map);
}

static void
check_positive_fold_and_fs2cs(enum agx_chip chip, uint64_t features,
                              bool compressed)
{
   struct clear_fold_fixture f;
   fixture_init(&f, chip, features, 1, VK_FORMAT_R8G8B8A8_SRGB,
                VK_FORMAT_UNDEFINED, compressed);
   struct hk_rendering_state *render = &f.cmd->state.gfx.render;

   /* On AGX3B compressed LOAD_OP_LOAD, a 4-vert non-blended quad is refused by
    * FS2CS before folding because of the 32x32 block-store RMW load. */
   if (agx_chip_native_agx3(chip) && compressed) {
      f.cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(f.cmd, false, 4, 1, 0, 0, 0));
      CHECK(!f.cmd->state.fs2cs.pending);
   }

   struct hk_cclear_pass dummy_cclear = {0};
   f.cs->cclear = &dummy_cclear;
   f.cmd->m5_superset.tracking = true;
   const uint64_t old_bg_usc = f.cs->cr.bg.main.usc;

   const VkClearAttachment clear_att = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .colorAttachment = 0,
      .clearValue.color.float32 = {0.0f, 0.0f, 0.0f, 1.0f},
   };
   const VkClearRect full_rect = {
      .rect = {{0, 0}, {64, 64}},
      .baseArrayLayer = 0,
      .layerCount = 1,
   };

   g_meta_clear_calls = 0;
   g_fs2cs_flush_calls = 0;
   hk_CmdClearAttachments(hk_cmd_buffer_to_handle(f.cmd), 1, &clear_att, 1,
                          &full_rect);
   CHECK(g_meta_clear_calls == 0);
   CHECK(g_fs2cs_flush_calls == 0);
   CHECK(!vk_command_buffer_has_error(&f.cmd->vk));
   CHECK(f.cs->stats.cmds == 0);
   CHECK(render->color_written == 0);
   CHECK(!render->color_tib_touched);
   CHECK(f.cs->user_color_written_mask == 0);
   CHECK(render->color_att[0].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
   CHECK(render->color_att[0].clear);
   CHECK(!render->color_att[0].undef_load);
   CHECK(memcmp(render->color_att[0].clear_colour, &clear_att.clearValue,
                sizeof(render->color_att[0].clear_colour)) == 0);
   CHECK(f.cs->cr.bg.main.usc != 0 && f.cs->cr.bg.main.usc != old_bg_usc);
   CHECK(render->cr.bg.main.usc == f.cs->cr.bg.main.usc);
   CHECK(render->empty_tiles_other);
   CHECK(f.cs->cr.process_empty_tiles);
   CHECK((render->tile_clears & VK_IMAGE_ASPECT_COLOR_BIT) != 0);
   CHECK(render->unstored_clears == 0);
   CHECK((f.cs->bg_live_mask & BITFIELD_BIT(0)) != 0);
   CHECK((f.cs->stale_atts & BITFIELD_BIT(0)) != 0);
   CHECK(f.cs->cclear == NULL);
   CHECK(!render->copy_1to1.valid);
   CHECK(!f.cmd->state.gfx.direct_draw_fast.valid);
   CHECK(!f.cmd->m5_superset.tracking);
   CHECK(f.cs->intra_pack.first_pass.att[0].load_op ==
         VK_ATTACHMENT_LOAD_OP_CLEAR);
   CHECK(f.cmd->render_pack.head_pass.att[0].load_op ==
         VK_ATTACHMENT_LOAD_OP_CLEAR);
   if (agx_chip_isa(chip) == AGX_ISA_AGX3) {
      CHECK((f.cs->bg_clear_fill_rt & 3u) == AGX_EPILOG_CLEAR_FILL_BLACK_OPAQUE);
      CHECK(render->bg_clear_fill_rt == f.cs->bg_clear_fill_rt);
   }
   if (agx_chip_g17_m5(chip)) {
      CHECK(f.cs->tile_resources.primary_bytes >=
            f.cs->cr.bg.main.primary_storage_B);
      CHECK(f.cs->tile_resources.secondary_bytes >=
            f.cs->cr.bg.main.staging_storage_B);
   }

   /* Repeated full-area clear via multi-rect union overwrites clear_colour and
    * bg_clear_fill_rt cleanly without invoking meta clear. */
   const VkClearAttachment clear_zero = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .colorAttachment = 0,
      .clearValue.color.float32 = {0.0f, 0.0f, 0.0f, 0.0f},
   };
   const VkClearRect two_rects[2] = {
      {.rect = {{0, 0}, {16, 16}}, .baseArrayLayer = 0, .layerCount = 1},
      {.rect = {{0, 0}, {64, 64}}, .baseArrayLayer = 0, .layerCount = 1},
   };
   hk_CmdClearAttachments(hk_cmd_buffer_to_handle(f.cmd), 1, &clear_zero, 2,
                          two_rects);
   CHECK(g_meta_clear_calls == 0);
   CHECK(memcmp(render->color_att[0].clear_colour, &clear_zero.clearValue,
                sizeof(render->color_att[0].clear_colour)) == 0);
   if (agx_chip_isa(chip) == AGX_ISA_AGX3)
      CHECK((f.cs->bg_clear_fill_rt & 3u) == AGX_EPILOG_CLEAR_FILL_ZERO);

   /* After folding LOAD_OP_LOAD -> LOAD_OP_CLEAR, the following 4-vert
    * non-blended quad draw is now admitted by FS2CS on AGX3B compressed RTs! */
   if (agx_chip_native_agx3(chip) && compressed) {
      f.cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(f.cmd, false, 4, 1, 0, 0, 0));
      CHECK(f.cmd->state.fs2cs.pending);
   }

   fixture_destroy(&f);
}

static void
check_positive_multi_rt_and_dont_care(void)
{
   struct clear_fold_fixture f;
   fixture_init(&f, AGX_CHIP_G15S, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, 2,
                VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT, true);
   struct hk_rendering_state *render = &f.cmd->state.gfx.render;
   render->color_att[1].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;

   /* Clear only RT1 (STORE_OP_DONT_CARE) with duplicate entries: last wins,
    * RT0 stays LOAD_OP_LOAD, unstored_clears set without forcing
    * process_empty_tiles. */
   const VkClearAttachment atts[2] = {
      {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 1,
         .clearValue.color.float32 = {1.0f, 0.0f, 0.0f, 1.0f},
      },
      {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 1,
         .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
      },
   };
   const VkClearRect full_rect = {
      .rect = {{0, 0}, {64, 64}},
      .baseArrayLayer = 0,
      .layerCount = 1,
   };

   g_meta_clear_calls = 0;
   hk_CmdClearAttachments(hk_cmd_buffer_to_handle(f.cmd), 2, atts, 1,
                          &full_rect);
   CHECK(g_meta_clear_calls == 0);
   CHECK(render->color_att[0].load_op == VK_ATTACHMENT_LOAD_OP_LOAD);
   CHECK(render->color_att[1].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
   CHECK(memcmp(render->color_att[1].clear_colour, &atts[1].clearValue,
                sizeof(render->color_att[1].clear_colour)) == 0);
   CHECK(!f.cs->cr.process_empty_tiles);
   CHECK(!render->empty_tiles_other);
   CHECK((render->unstored_clears & VK_IMAGE_ASPECT_COLOR_BIT) != 0);
   CHECK(f.cs->intra_pack.first_pass.att[0].load_op ==
         VK_ATTACHMENT_LOAD_OP_LOAD);
   CHECK(f.cs->intra_pack.first_pass.att[1].load_op ==
         VK_ATTACHMENT_LOAD_OP_CLEAR);
   CHECK(f.cmd->render_pack.head_pass.att[1].load_op ==
         VK_ATTACHMENT_LOAD_OP_CLEAR);

   /* No-op filtered clear (out-of-range colorAttachment and unbound depth)
    * must neither flush a deferred FS2CS draw nor call meta clear. */
   f.cmd->state.fs2cs.pending = true;
   g_fs2cs_flush_calls = 0;
   const VkClearAttachment noop_atts[2] = {
      {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = 7},
      {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT},
   };
   hk_CmdClearAttachments(hk_cmd_buffer_to_handle(f.cmd), 2, noop_atts, 1,
                          &full_rect);
   CHECK(g_meta_clear_calls == 0);
   CHECK(g_fs2cs_flush_calls == 0);
   CHECK(f.cmd->state.fs2cs.pending);
   f.cmd->state.fs2cs.pending = false;

   fixture_destroy(&f);
}

static void
check_positive_secondary_contents(void)
{
   const VkRenderingFlags flag_cases[2] = {
      VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
      VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
         VK_RENDERING_CONTENTS_INLINE_BIT_KHR,
   };
   const VkClearAttachment clear_att = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .colorAttachment = 0,
      .clearValue.color.float32 = {0.0f, 0.0f, 0.0f, 1.0f},
   };
   const VkClearRect full_rect = {
      .rect = {{0, 0}, {64, 64}},
      .baseArrayLayer = 0,
      .layerCount = 1,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(flag_cases); ++i) {
      struct clear_fold_fixture f;
      fixture_init(&f, AGX_CHIP_G15S, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH,
                   1, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_UNDEFINED, true);
      struct hk_rendering_state *render = &f.cmd->state.gfx.render;
      render->flags |= flag_cases[i];

      g_meta_clear_calls = 0;
      g_fs2cs_flush_calls = 0;
      hk_CmdClearAttachments(hk_cmd_buffer_to_handle(f.cmd), 1, &clear_att, 1,
                             &full_rect);
      CHECK(g_meta_clear_calls == 0);
      CHECK(g_fs2cs_flush_calls == 0);
      CHECK(!vk_command_buffer_has_error(&f.cmd->vk));
      CHECK(f.cs->stats.cmds == 0);
      CHECK(render->color_att[0].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(render->color_att[0].clear);
      CHECK(f.cs->intra_pack.first_pass.att[0].load_op ==
            VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(f.cmd->render_pack.head_pass.att[0].load_op ==
            VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(hk_fs2cs_try_defer_draw(f.cmd, false, 4, 1, 0, 0, 0));
      CHECK(f.cmd->state.fs2cs.pending);

      fixture_destroy(&f);
   }
}

static void
check_negative_fail_closed(void)
{
   const VkClearAttachment color_clear = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .colorAttachment = 0,
      .clearValue.color.float32 = {0.5f, 0.25f, 0.125f, 1.0f},
   };
   const VkClearRect full_rect = {
      .rect = {{0, 0}, {64, 64}},
      .baseArrayLayer = 0,
      .layerCount = 1,
   };

   for (unsigned tc = 0; tc < 24; ++tc) {
      struct clear_fold_fixture f;
      fixture_init(&f, AGX_CHIP_G15S, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH,
                   1, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_UNDEFINED, true);
      struct hk_rendering_state *render = &f.cmd->state.gfx.render;
      VkClearAttachment att = color_clear;
      VkClearRect rect = full_rect;
      struct hk_cs other_cs = {.type = HK_CS_VDM};
      bool expect_fs2cs_flush = false;

      switch (tc) {
      case 0: /* Partial width */
         rect.rect.extent.width = 63;
         break;
      case 1: /* Partial height */
         rect.rect.extent.height = 63;
         break;
      case 2: /* Non-zero offset */
         rect.rect.offset.x = 1;
         break;
      case 3: /* Non-zero baseArrayLayer */
         rect.baseArrayLayer = 1;
         break;
      case 4: /* Zero layerCount */
         rect.layerCount = 0;
         break;
      case 5: /* Mixed Color + active Depth */
         render->depth_att.iview = f.depth_view;
         render->depth_att.vk_format = VK_FORMAT_D32_SFLOAT;
         render->active_depth = true;
         att.aspectMask =
            VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT;
         break;
      case 6: /* Deferred FS2CS draw already pending (must flush, not fold!) */
         f.cmd->state.fs2cs.pending = true;
         expect_fs2cs_flush = true;
         break;
      case 7: /* Non-empty VDM */
         f.cs->stats.cmds = 1;
         break;
      case 8: /* color_written already set */
         render->color_written = BITFIELD_BIT(0);
         break;
      case 9: /* color_tib_touched already set */
         render->color_tib_touched = true;
         break;
      case 10: /* Conditional rendering active */
         f.cmd->state.conditional.active = true;
         break;
      case 11: /* Secondary command buffer */
         f.cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
         break;
      case 12: /* Incomplete render area */
         render->cr.whole_attachments = false;
         break;
      case 13: /* Resuming pass */
         render->flags |= VK_RENDERING_RESUMING_BIT;
         break;
      case 14: /* Suspending pass */
         render->flags |= VK_RENDERING_SUSPENDING_BIT;
         break;
      case 15: /* Secondary contents combined with suspending pass */
         render->flags |= VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
                          VK_RENDERING_SUSPENDING_BIT;
         break;
      case 16: /* Layered pass */
         render->layer_count = 2;
         render->cr.layers = 2;
         break;
      case 17: /* Multiview pass */
         render->view_mask = 0x3;
         break;
      case 18: /* MSAA pass */
         render->tilebuffer.nr_samples = 4;
         break;
      case 19: /* Spilled tilebuffer */
         render->tilebuffer.spilled[0] = true;
         break;
      case 20: /* STORE_OP_NONE */
         render->color_att[0].store_op = VK_ATTACHMENT_STORE_OP_NONE;
         break;
      case 21: /* Continued pass */
         f.cs->m5_continued_pass = true;
         break;
      case 22: /* Resolve mode set */
         render->color_att[0].resolve_mode = VK_RESOLVE_MODE_AVERAGE_BIT;
         break;
      case 23: /* Active occlusion query / marker / post_gfx / remapped */
         f.cmd->state.oq_pending_render = &other_cs;
         break;
      default:
         abort();
      }

      const bool expect_fs2cs_defer =
         tc == 0 || tc == 1 || tc == 2 || tc == 12;

      g_meta_clear_calls = 0;
      g_fs2cs_flush_calls = 0;
      hk_CmdClearAttachments(hk_cmd_buffer_to_handle(f.cmd), 1, &att, 1, &rect);
      if (expect_fs2cs_defer) {
         CHECK(g_meta_clear_calls == 0);
         CHECK(f.cmd->state.fs2cs.pending_clear);
         CHECK(!f.cmd->state.fs2cs.pending);
      } else {
         if (g_meta_clear_calls != 1) {
            fprintf(stderr, "negative tc=%u folded unexpectedly (meta=%u)\n", tc,
                    g_meta_clear_calls);
            abort();
         }
         CHECK(!f.cmd->state.fs2cs.pending_clear);
      }
      CHECK(g_fs2cs_flush_calls == (expect_fs2cs_flush ? 1u : 0u));
      CHECK(render->color_att[0].load_op == VK_ATTACHMENT_LOAD_OP_LOAD);
      CHECK(!render->color_att[0].clear);
      CHECK(f.cs->intra_pack.first_pass.att[0].load_op ==
            VK_ATTACHMENT_LOAD_OP_LOAD);
      CHECK(f.cmd->render_pack.head_pass.att[0].load_op ==
            VK_ATTACHMENT_LOAD_OP_LOAD);

      fixture_destroy(&f);
   }
}

static void
check_subrect_clear_deferral(void)
{
   struct clear_fold_fixture f;
   fixture_init(&f, AGX_CHIP_G15S, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH,
                1, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_UNDEFINED, true);
   struct hk_rendering_state *render = &f.cmd->state.gfx.render;
   struct vk_dynamic_graphics_state *dyn = &f.cmd->vk.dynamic_graphics_state;

   const VkClearAttachment att = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .colorAttachment = 0,
      .clearValue = {.color = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}}},
   };
   const VkClearRect sub_rect = {
      .rect = {{4, 8}, {28, 40}},
      .baseArrayLayer = 0,
      .layerCount = 1,
   };

   /* Subrect clear on compressed R8G8B8A8_SRGB LOAD_OP_LOAD does not fold
    * into loadOp=CLEAR, but defers cleanly into FS2CS pending_clear. */
   g_meta_clear_calls = 0;
   g_fs2cs_flush_calls = 0;
   hk_CmdClearAttachments(hk_cmd_buffer_to_handle(f.cmd), 1, &att, 1, &sub_rect);
   CHECK(g_meta_clear_calls == 0);
   CHECK(g_fs2cs_flush_calls == 0);
   CHECK(f.cmd->state.fs2cs.pending_clear);
   CHECK(!f.cmd->state.fs2cs.pending);
   CHECK(f.cmd->state.fs2cs.pending_clear_x0 == 4 &&
         f.cmd->state.fs2cs.pending_clear_y0 == 8 &&
         f.cmd->state.fs2cs.pending_clear_x1 == 32 &&
         f.cmd->state.fs2cs.pending_clear_y1 == 48);
   CHECK(render->color_att[0].load_op == VK_ATTACHMENT_LOAD_OP_LOAD);

   /* Blended 6-vertex TRIANGLE_LIST draw fuses directly with pending_clear. */
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->cb.attachments[0].blend_enable = true;
   dyn->cb.attachments[0].src_color_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA;
   dyn->cb.attachments[0].dst_color_blend_factor =
      VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
   dyn->cb.attachments[0].src_alpha_blend_factor = VK_BLEND_FACTOR_ONE;
   dyn->cb.attachments[0].dst_alpha_blend_factor = VK_BLEND_FACTOR_ZERO;
   CHECK(hk_fs2cs_try_defer_draw(f.cmd, false, 6, 1, 0, 0, 0));
   CHECK(f.cmd->state.fs2cs.pending && f.cmd->state.fs2cs.pending_clear);

   /* A second CmdClearAttachments flushes the pending clear+draw and emits
    * meta clear cleanly. */
   g_meta_clear_calls = 0;
   g_fs2cs_flush_calls = 0;
   hk_CmdClearAttachments(hk_cmd_buffer_to_handle(f.cmd), 1, &att, 1, &sub_rect);
   CHECK(g_fs2cs_flush_calls == 1);
   CHECK(g_meta_clear_calls == 1);
   CHECK(!f.cmd->state.fs2cs.pending && !f.cmd->state.fs2cs.pending_clear);

   /* LOAD_OP_CLEAR refuses subrect clear deferral (keeps pass clear intact). */
   render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
   g_meta_clear_calls = 0;
   g_fs2cs_flush_calls = 0;
   hk_CmdClearAttachments(hk_cmd_buffer_to_handle(f.cmd), 1, &att, 1, &sub_rect);
   CHECK(g_fs2cs_flush_calls == 0);
   CHECK(g_meta_clear_calls == 1);
   CHECK(!f.cmd->state.fs2cs.pending_clear);

   fixture_destroy(&f);
}

/* The uniforms of a background that clears a rectangle. */
struct clear_rect_uniforms {
   float color[4];
   uint32_t rect[4];
};

static bool
uploaded(const struct clear_fold_fixture *f, const struct clear_rect_uniforms *u)
{
   const uint8_t *map = f->cmd->uploader.main.map;
   for (uint32_t o = 0; o + sizeof(*u) <= f->cmd->uploader.main.capacity;
        o += 4) {
      if (!memcmp(map + o, u, sizeof(*u)))
         return true;
   }
   return false;
}

static const VkClearAttachment rect_clear = {
   .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
   .colorAttachment = 0,
   .clearValue = {.color = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}}},
};

/* A deferred clear of a part of the target, with a draw that FS2CS refuses
 * behind it, goes into the background program. The target is still loaded. */
static void
check_clear_rect_fold(enum agx_chip chip, VkFormat format)
{
   const struct {
      VkRect2D rect;
      uint32_t clamped[4];
   } cases[] = {
      {{{0, 0}, {29, 56}}, {0, 0, 29, 56}},
      {{{0, 0}, {8, 8}}, {0, 0, 8, 8}},
      {{{4, 8}, {28, 40}}, {4, 8, 28, 40}},
      {{{63, 63}, {1, 1}}, {63, 63, 1, 1}},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct clear_fold_fixture f;
      fixture_init(&f, chip, 0, 1, format, VK_FORMAT_UNDEFINED, true);
      struct hk_rendering_state *render = &f.cmd->state.gfx.render;
      const VkClearRect rect = {.rect = cases[i].rect, .layerCount = 1};
      struct hk_cclear_pass dummy_cclear = {0};
      f.cs->cclear = &dummy_cclear;
      f.cmd->m5_superset.tracking = true;
      f.cmd->m5_superset.patchable = true;
      render->cr.bg.partial.usc = f.cs->cr.bg.partial.usc = 0x2220000;
      const uint64_t old_usc = f.cs->cr.bg.main.usc;

      g_meta_clear_calls = 0;
      hk_CmdClearAttachments(hk_cmd_buffer_to_handle(f.cmd), 1, &rect_clear, 1,
                             &rect);
      CHECK(f.cmd->state.fs2cs.pending_clear && !f.cs->bg_clear_rect);
      hk_fs2cs_fold_pending_clear(f.cmd);
      CHECK(!f.cmd->state.fs2cs.pending_clear && f.cs->bg_clear_rect);
      CHECK(g_meta_clear_calls == 0);
      CHECK(!vk_command_buffer_has_error(&f.cmd->vk));

      const struct clear_rect_uniforms want = {
         .color = {0.25f, 0.5f, 0.75f, 1.0f},
         .rect = {cases[i].clamped[0], cases[i].clamped[1],
                  cases[i].clamped[2], cases[i].clamped[3]},
      };
      CHECK(uploaded(&f, &want));

      /* Only the first background changes. Those of a partial render and of a
       * continuation reload what the tiles stored. */
      CHECK(f.cs->cr.bg.main.usc && f.cs->cr.bg.main.usc != old_usc);
      if (chip == AGX_CHIP_G17P)
         CHECK(f.cs->cr.bg.main.rsrc_spec != 0);
      CHECK(render->cr.bg.main.usc == f.cs->cr.bg.main.usc);
      CHECK(render->cr.bg.main.rsrc_spec == f.cs->cr.bg.main.rsrc_spec);
      CHECK(render->cr.bg.partial.usc == 0x2220000 &&
            f.cs->cr.bg.partial.usc == 0x2220000);

      /* The pixels around the rectangle are still those of the image. */
      CHECK(render->color_att[0].load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
            !render->color_att[0].clear && render->tile_clears == 0 &&
            render->unstored_clears == 0);

      /* The state of a drawn clear, and all tiles are stored. */
      CHECK(render->color_written == 1 && render->color_tib_touched &&
            f.cs->user_color_written_mask == 1 && (f.cs->stale_atts & 1));
      CHECK(f.cs->cr.process_empty_tiles && render->empty_tiles_other);
      CHECK(!render->copy_1to1.valid && !f.cs->cclear &&
            !f.cmd->state.gfx.direct_draw_fast.valid &&
            !f.cmd->m5_superset.tracking && !f.cmd->m5_superset.patchable);

      /* Nothing may drop or replace the background. */
      CHECK(!f.cmd->render_pack.head && !f.cs->intra_pack_has_first);
      f.cs->g17p_pass_ends = f.cs->area_origin_zero = true;
      f.cs->cr.whole_attachments = true;
      f.cs->cr.layers = 1;
      f.cs->tib = render->tilebuffer;
      CHECK(!hk_dead_clear_cs_eligible(f.cs));
      f.cs->bg_clear_rect = false;
      CHECK(hk_dead_clear_cs_eligible(f.cs));
      f.cs->bg_clear_rect = true;
      CHECK(!hk_fs2cs_try_defer_draw(f.cmd, false, 4, 1, 0, 0, 0));

      /* A second clear before the draw is drawn. */
      hk_CmdClearAttachments(hk_cmd_buffer_to_handle(f.cmd), 1, &rect_clear, 1,
                             &rect);
      CHECK(g_meta_clear_calls == 1 && !f.cmd->state.fs2cs.pending_clear);

      /* The stream stays, although it has no draw. */
      CHECK(!hk_optimize_empty_vdm(f.cmd));
      CHECK(f.cs->scissor.size == AGX_SCISSOR_LENGTH);
      util_dynarray_fini(&f.cs->scissor);
      fixture_destroy(&f);
   }
}

/* The rectangle is cut to the target, including negative offsets and overflow. */
static void
check_clear_rect_clamp(enum agx_chip chip)
{
   static const struct {
      VkRect2D in;
      uint32_t want_rect[4];
   } cases[] = {
      {{{40, 50}, {UINT32_MAX, 100}}, {40, 50, 24, 14}},
      {{{-8, -12}, {24, 30}}, {0, 0, 16, 18}},
      {{{-4, 10}, {200, 100}}, {0, 10, 64, 54}},
      {{{INT32_MIN, -100}, {UINT32_MAX, UINT32_MAX}}, {0, 0, 64, 64}},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct clear_fold_fixture f;
      fixture_init(&f, chip, 0, 1, VK_FORMAT_R8G8B8A8_SRGB,
                   VK_FORMAT_UNDEFINED, true);
      const VkClearRect rect = {.rect = cases[i].in, .layerCount = 1};
      CHECK(hk_try_fold_clear_rect(f.cmd, &rect_clear, &rect));
      const struct clear_rect_uniforms want = {
         .color = {0.25f, 0.5f, 0.75f, 1.0f},
         .rect = {cases[i].want_rect[0], cases[i].want_rect[1],
                  cases[i].want_rect[2], cases[i].want_rect[3]},
      };
      CHECK(uploaded(&f, &want));
      fixture_destroy(&f);
   }
}

/* Everything else leaves the pass as it was, for a drawn clear. */
static void
check_clear_rect_refusals(enum agx_chip base_chip)
{
   for (unsigned tc = 0; tc < 40; ++tc) {
      const enum agx_chip chip = tc == 0   ? AGX_CHIP_G16G
                                 : tc == 1 ? AGX_CHIP_G15S
                                           : base_chip;
      const VkFormat format =
         tc == 2 ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_SRGB;
      struct clear_fold_fixture f;
      fixture_init(&f, chip, 0, tc == 3 ? 2 : 1, format,
                   VK_FORMAT_R8G8B8A8_UNORM, true);
      struct hk_rendering_state *render = &f.cmd->state.gfx.render;
      struct hk_attachment *a = &render->color_att[0];
      struct hk_cs other = {.type = HK_CS_VDM};
      VkClearAttachment att = rect_clear;
      VkClearRect rect = {.rect = {{0, 0}, {29, 56}}, .layerCount = 1};

      switch (tc) {
      case 0: case 1: case 2: case 3: break;
      case 4: render->cr.width = render->area.extent.width = 129; break;
      case 5: render->cr.height = render->area.extent.height = 129; break;
      case 6: render->area.extent.width = 63; break;
      case 7: render->area.offset.x = 1; break;
      case 8: render->cr.whole_attachments = false; break;
      case 9: render->layer_count = render->cr.layers = 2; break;
      case 10: render->view_mask = 1; break;
      case 11: render->tilebuffer.nr_samples = 4; break;
      case 12: render->tilebuffer.spilled[0] = true; break;
      case 13: render->flags |= VK_RENDERING_SUSPENDING_BIT; break;
      case 14: render->flags |= VK_RENDERING_RESUMING_BIT; break;
      case 15: render->resumed_in_cb = true; break;
      case 16: render->depth_att.iview = f.depth_view; break;
      case 17: render->stencil_att.iview = f.depth_view; break;
      case 18: a->load_op = VK_ATTACHMENT_LOAD_OP_CLEAR; break;
      case 19: a->load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE; break;
      case 20: a->store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE; break;
      case 21: a->store_op = VK_ATTACHMENT_STORE_OP_NONE; break;
      case 22: a->resolve_mode = VK_RESOLVE_MODE_AVERAGE_BIT; break;
      case 23: render->color_written = 1; break;
      case 24: render->color_read = 1; break;
      case 25: f.cs->stats.cmds = 1; break;
      case 26: f.cs->m5_continued_pass = true; break;
      case 27: f.cs->g17p_pass_begins = false; break;
      case 28: f.cmd->current_cs.pre_gfx = &other; break;
      case 29: f.cmd->current_cs.post_gfx = &other; break;
      case 30: f.cmd->state.oq_pending_render = &other; break;
      case 31: f.cmd->state.conditional.active = true; break;
      case 32: f.cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY; break;
      case 33: f.cmd->state.fs2cs.pending = true; break;
      case 34: rect.baseArrayLayer = 1; break;
      case 35: rect.rect.offset.x = 64; break;
      case 36: att.colorAttachment = 1; break;
      case 37: rect.rect = (VkRect2D){{-20, -10}, {16, 10}}; break;
      case 38: rect.rect = (VkRect2D){{-10, 0}, {10, 16}}; break;
      case 39: rect.rect = (VkRect2D){{0, -16}, {16, 16}}; break;
      default: abort();
      }

      const struct hk_rendering_state render_before = *render;
      const uint64_t usc = f.cs->cr.bg.main.usc;
      if (hk_try_fold_clear_rect(f.cmd, &att, &rect)) {
         fprintf(stderr, "clear rect tc=%u folded unexpectedly\n", tc);
         abort();
      }
      CHECK(!memcmp(&render_before, render, sizeof(*render)));
      CHECK(f.cs->cr.bg.main.usc == usc && !f.cs->bg_clear_rect &&
            !f.cs->cr.process_empty_tiles && !f.cs->user_color_written_mask &&
            f.cs->intra_pack_has_first && f.cmd->render_pack.head &&
            !vk_command_buffer_has_error(&f.cmd->vk));
      fixture_destroy(&f);
   }

   /* A clear that begins the pass is a load op, not one of the pass. */
   struct clear_fold_fixture f;
   fixture_init(&f, base_chip, 0, 1, VK_FORMAT_R8G8B8A8_SRGB,
                VK_FORMAT_UNDEFINED, true);
   f.cmd->state.fs2cs.pending_clear = true;
   f.cmd->state.fs2cs.pending_clear_from_begin_rendering = true;
   f.cmd->state.fs2cs.pending_clear_att = rect_clear;
   f.cmd->state.fs2cs.pending_clear_rect =
      (VkClearRect){.rect = {{0, 0}, {8, 8}}, .layerCount = 1};
   hk_fs2cs_fold_pending_clear(f.cmd);
   CHECK(f.cmd->state.fs2cs.pending_clear && !f.cs->bg_clear_rect);
   fixture_destroy(&f);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_positive_fold_and_fs2cs(AGX_CHIP_G15S,
                                 DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH,
                                 true);
   check_positive_fold_and_fs2cs(AGX_CHIP_G15G, 0, true);
   check_positive_fold_and_fs2cs(AGX_CHIP_G17G, 0, false);
   check_positive_fold_and_fs2cs(AGX_CHIP_G13G, 0, false);
   check_positive_multi_rt_and_dont_care();
   check_positive_secondary_contents();
   check_negative_fail_closed();
   check_subrect_clear_deferral();
   check_clear_rect_fold(AGX_CHIP_G17P, VK_FORMAT_R8G8B8A8_SRGB);
   check_clear_rect_fold(AGX_CHIP_G17P, VK_FORMAT_R8G8B8A8_UNORM);
   check_clear_rect_fold(AGX_CHIP_G17P, VK_FORMAT_B8G8R8A8_UNORM);
   check_clear_rect_fold(AGX_CHIP_G17P, VK_FORMAT_B8G8R8A8_SRGB);
   check_clear_rect_fold(AGX_CHIP_G17P, VK_FORMAT_A2B10G10R10_UNORM_PACK32);
   check_clear_rect_fold(AGX_CHIP_G17S, VK_FORMAT_R8G8B8A8_SRGB);
   check_clear_rect_fold(AGX_CHIP_G17S, VK_FORMAT_R8G8B8A8_UNORM);
   check_clear_rect_fold(AGX_CHIP_G17S, VK_FORMAT_B8G8R8A8_SRGB);
   check_clear_rect_fold(AGX_CHIP_G17C, VK_FORMAT_A2B10G10R10_UNORM_PACK32);
   check_clear_rect_clamp(AGX_CHIP_G17P);
   check_clear_rect_clamp(AGX_CHIP_G17S);
   check_clear_rect_refusals(AGX_CHIP_G17P);
   check_clear_rect_refusals(AGX_CHIP_G17S);
   glsl_type_singleton_decref();
   puts("hk_clear_attachments_fold: all positive and fail-closed checks passed");
   return 0;
}
