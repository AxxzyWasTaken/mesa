/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Exercise Gallium Aurora clear_texture, clear_render_target, and
 * clear_depth_stencil under the no-op DRM shim across chips (M1..M6).
 * Verifies GPU submission (no CPU texture_map fallback) for renderable color,
 * sRGB, integer, reinterpreted non-renderable, depth, stencil, combined Z/S
 * (depth-only, stencil-only, and both), sub-boxes, layers, 3D, cube, 1D,
 * MSAA, render condition handling, framebuffer preservation, and threaded
 * context dispatch, while keeping block-compressed textures on the SW path. */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "pipe/p_context.h"
#include "pipe/p_defines.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/format/u_format.h"
#include "util/box.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_surface.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

static const char *context = "";

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, context,       \
                 #expr);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static int (*real_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *);
static struct drm_asahi_cmd_render renders[32];
static unsigned num_renders;
static unsigned num_computes;

static int
capture_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
               struct agx_submit_virt *virt)
{
   const uint8_t *data = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   struct drm_asahi_cmd_header h;
   for (size_t i = 0; i + sizeof(h) <= submit->cmdbuf_size;
        i += sizeof(h) + h.size) {
      memcpy(&h, data + i, sizeof(h));
      if (h.size > submit->cmdbuf_size - i - sizeof(h))
         break;
      if (h.cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         num_computes++;
         continue;
      }
      if (h.cmd_type != DRM_ASAHI_CMD_RENDER)
         continue;
      if (num_renders < ARRAY_SIZE(renders)) {
         struct drm_asahi_cmd_render *r = &renders[num_renders];
         memset(r, 0, sizeof(*r));
         memcpy(r, data + i + sizeof(h), MIN2(h.size, sizeof(*r)));
      }
      num_renders++;
   }
   return real_submit(dev, submit, virt);
}

static void *(*real_texture_map)(struct pipe_context *, struct pipe_resource *,
                                 unsigned, unsigned, const struct pipe_box *,
                                 struct pipe_transfer **);
static unsigned num_texture_maps;

static void *
counting_texture_map(struct pipe_context *pipe, struct pipe_resource *res,
                     unsigned level, unsigned usage,
                     const struct pipe_box *box,
                     struct pipe_transfer **transfer)
{
   num_texture_maps++;
   return real_texture_map(pipe, res, level, usage, box, transfer);
}

static void
reset_counters(void)
{
   num_renders = 0;
   num_computes = 0;
   num_texture_maps = 0;
}

static unsigned
num_gpu_cmds(void)
{
   return num_renders + num_computes;
}

static struct pipe_resource *
create_tex(struct pipe_screen *screen, enum pipe_texture_target target,
           enum pipe_format format, unsigned w, unsigned h, unsigned d,
           unsigned array_size, unsigned last_level, unsigned nr_samples,
           unsigned bind)
{
   struct pipe_resource templ = {
      .target = target,
      .format = format,
      .width0 = w,
      .height0 = h,
      .depth0 = d,
      .array_size = array_size,
      .last_level = last_level,
      .nr_samples = nr_samples,
      .nr_storage_samples = nr_samples,
      .bind = bind,
      .usage = PIPE_USAGE_DEFAULT,
   };
   return screen->resource_create(screen, &templ);
}

static void
check_color_clear_tex(struct pipe_screen *screen, struct pipe_context *pctx,
                      const char *label, enum pipe_texture_target target,
                      enum pipe_format format, unsigned w, unsigned h,
                      unsigned d, unsigned array_size, unsigned last_level,
                      unsigned clear_level, unsigned nr_samples,
                      const struct pipe_box *box, const void *data)
{
   context = label;
   const bool renderable = screen->is_format_supported(
      screen, format, target, nr_samples, nr_samples, PIPE_BIND_RENDER_TARGET);
   struct pipe_resource *tex =
      create_tex(screen, target, format, w, h, d, array_size, last_level,
                 nr_samples,
                 PIPE_BIND_SAMPLER_VIEW |
                    (renderable ? PIPE_BIND_RENDER_TARGET : 0));
   CHECK(tex);

   reset_counters();
   pctx->clear_texture(pctx, tex, clear_level, box, data);
   pctx->flush(pctx, NULL, 0);

   CHECK(num_texture_maps == 0);
   CHECK(num_gpu_cmds() >= 1);

   pipe_resource_reference(&tex, NULL);
}

static void
test_color_formats(struct pipe_screen *screen, struct pipe_context *pctx)
{
   const uint32_t data[4] = {0x3f000000u, 0x3e800000u, 0x3f400000u, 0x3f800000u};
   const int32_t idata[4] = {-100, 42, -7, 127};
   struct pipe_box full = {.x = 0, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1};
   struct pipe_box sub = {.x = 8, .y = 12, .z = 0, .width = 24, .height = 20, .depth = 1};

   static const enum pipe_format fmts[] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_B8G8R8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_SRGB,
      PIPE_FORMAT_R8G8B8A8_SNORM,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R11G11B10_FLOAT,
      PIPE_FORMAT_R10G10B10A2_UNORM,
      PIPE_FORMAT_R9G9B9E5_FLOAT,
      PIPE_FORMAT_R8_SINT,
      PIPE_FORMAT_R8G8B8A8_UINT,
      PIPE_FORMAT_R16G16B16A16_SINT,
      PIPE_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R10G10B10A2_UINT,
      PIPE_FORMAT_R10G10B10A2_SINT,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(fmts); ++i) {
      const void *src = util_format_is_pure_sint(fmts[i]) ? (const void *)idata
                                                          : (const void *)data;
      check_color_clear_tex(screen, pctx, "color full", PIPE_TEXTURE_2D,
                            fmts[i], 64, 64, 1, 1, 0, 0, 0, &full, src);
      check_color_clear_tex(screen, pctx, "color sub", PIPE_TEXTURE_2D,
                            fmts[i], 64, 64, 1, 1, 0, 0, 0, &sub, src);
   }

   /* 1D, 1D_ARRAY, 2D_ARRAY, CUBE, 3D (mip 0 & mip 1) */
   struct pipe_box b1d_full = {.x = 0, .y = 0, .z = 0, .width = 64, .height = 1, .depth = 1};
   struct pipe_box b1d_sub = {.x = 4, .y = 0, .z = 0, .width = 16, .height = 1, .depth = 1};
   check_color_clear_tex(screen, pctx, "1d full", PIPE_TEXTURE_1D,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 64, 1, 1, 1, 0, 0, 0,
                         &b1d_full, data);
   check_color_clear_tex(screen, pctx, "1d sub", PIPE_TEXTURE_1D,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 64, 1, 1, 1, 0, 0, 0,
                         &b1d_sub, data);

   struct pipe_box b1da = {.x = 4, .y = 0, .z = 1, .width = 16, .height = 1, .depth = 3};
   check_color_clear_tex(screen, pctx, "1d_array sub", PIPE_TEXTURE_1D_ARRAY,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 64, 1, 1, 4, 0, 0, 0,
                         &b1da, data);

   struct pipe_box barr_full = {.x = 0, .y = 0, .z = 0, .width = 32, .height = 32, .depth = 4};
   struct pipe_box barr_sub = {.x = 4, .y = 4, .z = 1, .width = 16, .height = 12, .depth = 2};
   check_color_clear_tex(screen, pctx, "2d_array full", PIPE_TEXTURE_2D_ARRAY,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32, 1, 4, 0, 0, 0,
                         &barr_full, data);
   check_color_clear_tex(screen, pctx, "2d_array sub", PIPE_TEXTURE_2D_ARRAY,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32, 1, 4, 0, 0, 0,
                         &barr_sub, data);

   struct pipe_box bcube = {.x = 0, .y = 0, .z = 0, .width = 32, .height = 32, .depth = 6};
   struct pipe_box bcube_sub = {.x = 4, .y = 4, .z = 1, .width = 12, .height = 12, .depth = 4};
   check_color_clear_tex(screen, pctx, "cube full", PIPE_TEXTURE_CUBE,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32, 1, 6, 0, 0, 0,
                         &bcube, data);
   check_color_clear_tex(screen, pctx, "cube sub", PIPE_TEXTURE_CUBE,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32, 1, 6, 0, 0, 0,
                         &bcube_sub, data);

   struct pipe_box b3d_m0 = {.x = 0, .y = 0, .z = 0, .width = 32, .height = 32, .depth = 4};
   struct pipe_box b3d_m1 = {.x = 2, .y = 2, .z = 0, .width = 8, .height = 8, .depth = 2};
   check_color_clear_tex(screen, pctx, "3d mip0 full", PIPE_TEXTURE_3D,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32, 4, 1, 2, 0, 0,
                         &b3d_m0, data);
   check_color_clear_tex(screen, pctx, "3d mip1 sub", PIPE_TEXTURE_3D,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32, 4, 1, 2, 1, 0,
                         &b3d_m1, data);

   /* MSAA 2x and 4x (single layer & array) */
   check_color_clear_tex(screen, pctx, "msaa4 full", PIPE_TEXTURE_2D,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 0, 4,
                         &full, data);
   check_color_clear_tex(screen, pctx, "msaa4 sub", PIPE_TEXTURE_2D,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 0, 4,
                         &sub, data);
   check_color_clear_tex(screen, pctx, "msaa4 int", PIPE_TEXTURE_2D,
                         PIPE_FORMAT_R8G8B8A8_UINT, 64, 64, 1, 1, 0, 0, 4,
                         &full, data);
   check_color_clear_tex(screen, pctx, "msaa4 array", PIPE_TEXTURE_2D_ARRAY,
                         PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32, 1, 4, 0, 0, 4,
                         &barr_sub, data);
}

static void
test_depth_stencil(struct pipe_screen *screen, struct pipe_context *pctx)
{
   struct pipe_box full = {.x = 0, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1};
   struct pipe_box sub = {.x = 8, .y = 8, .z = 0, .width = 24, .height = 24, .depth = 1};

   static const struct {
      const char *name;
      enum pipe_format fmt;
      bool has_z;
      bool has_s;
   } zs_cases[] = {
      {"z16", PIPE_FORMAT_Z16_UNORM, true, false},
      {"z24x8", PIPE_FORMAT_Z24X8_UNORM, true, false},
      {"z32f", PIPE_FORMAT_Z32_FLOAT, true, false},
      {"s8", PIPE_FORMAT_S8_UINT, false, true},
      {"z24s8", PIPE_FORMAT_Z24_UNORM_S8_UINT, true, true},
      {"z32fs8", PIPE_FORMAT_Z32_FLOAT_S8X24_UINT, true, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(zs_cases); ++i) {
      context = zs_cases[i].name;
      struct pipe_resource *tex =
         create_tex(screen, PIPE_TEXTURE_2D, zs_cases[i].fmt, 64, 64, 1, 1, 0,
                    0, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DEPTH_STENCIL);
      CHECK(tex);

      uint64_t packed = util_pack64_z_stencil(zs_cases[i].fmt, 0.5, 0x4d);

      /* Full clear_texture -> GPU fast clear (render or metadata compute), 0 maps */
      reset_counters();
      pctx->clear_texture(pctx, tex, 0, &full, &packed);
      pctx->flush(pctx, NULL, 0);
      CHECK(num_texture_maps == 0);
      CHECK(num_gpu_cmds() >= 1);
      if (num_renders >= 1) {
         CHECK((renders[0].depth.base != 0) == zs_cases[i].has_z);
         CHECK((renders[0].stencil.base != 0) == zs_cases[i].has_s);
      }

      /* Sub-box clear_texture -> GPU blitter clear, 0 texture maps */
      reset_counters();
      pctx->clear_texture(pctx, tex, 0, &sub, &packed);
      pctx->flush(pctx, NULL, 0);
      CHECK(num_texture_maps == 0);
      CHECK(num_renders == 1);
      CHECK((renders[0].depth.base != 0) == zs_cases[i].has_z);
      CHECK((renders[0].stencil.base != 0) == zs_cases[i].has_s);

      /* Depth-only and stencil-only clear_depth_stencil on combined Z/S must
       * leave the untouched plane absent from the render submission. */
      if (zs_cases[i].has_z && zs_cases[i].has_s) {
         struct pipe_surface surf;
         u_surface_default_template(&surf, tex);

         context = "zs depth-only full";
         reset_counters();
         pctx->clear_depth_stencil(pctx, &surf, PIPE_CLEAR_DEPTH, 0.25, 0xaa,
                                   0, 0, 64, 64, false);
         pctx->flush(pctx, NULL, 0);
         CHECK(num_texture_maps == 0);
         CHECK(num_gpu_cmds() >= 1);
         if (num_renders >= 1) {
            CHECK(renders[0].depth.base != 0);
            CHECK(renders[0].stencil.base == 0);
         }

         context = "zs stencil-only full";
         reset_counters();
         pctx->clear_depth_stencil(pctx, &surf, PIPE_CLEAR_STENCIL, 0.25, 0xaa,
                                   0, 0, 64, 64, false);
         pctx->flush(pctx, NULL, 0);
         CHECK(num_texture_maps == 0);
         CHECK(num_gpu_cmds() >= 1);
         if (num_renders >= 1) {
            CHECK(renders[0].depth.base == 0);
            CHECK(renders[0].stencil.base != 0);
         }

         context = "zs depth-only sub";
         reset_counters();
         pctx->clear_depth_stencil(pctx, &surf, PIPE_CLEAR_DEPTH, 0.75, 0x55,
                                   8, 8, 24, 24, false);
         pctx->flush(pctx, NULL, 0);
         CHECK(num_texture_maps == 0);
         CHECK(num_renders == 1);
         CHECK(renders[0].depth.base != 0);
         CHECK(renders[0].stencil.base == 0);

         context = "zs stencil-only sub";
         reset_counters();
         pctx->clear_depth_stencil(pctx, &surf, PIPE_CLEAR_STENCIL, 0.75, 0x55,
                                   8, 8, 24, 24, false);
         pctx->flush(pctx, NULL, 0);
         CHECK(num_texture_maps == 0);
         CHECK(num_renders == 1);
         CHECK(renders[0].depth.base == 0);
         CHECK(renders[0].stencil.base != 0);
      }

      pipe_resource_reference(&tex, NULL);
   }

   /* MSAA 4x Z24S8 + layered Z24S8 */
   context = "msaa4 z24s8";
   struct pipe_resource *ms_zs = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_Z24_UNORM_S8_UINT, 64, 64, 1, 1, 0,
      4, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DEPTH_STENCIL);
   CHECK(ms_zs);
   uint64_t packed = util_pack64_z_stencil(PIPE_FORMAT_Z24_UNORM_S8_UINT, 0.5, 99);
   reset_counters();
   pctx->clear_texture(pctx, ms_zs, 0, &full, &packed);
   pctx->flush(pctx, NULL, 0);
   CHECK(num_texture_maps == 0 && num_gpu_cmds() >= 1);
   reset_counters();
   pctx->clear_texture(pctx, ms_zs, 0, &sub, &packed);
   pctx->flush(pctx, NULL, 0);
   CHECK(num_texture_maps == 0 && num_renders == 1);
   pipe_resource_reference(&ms_zs, NULL);

   context = "array z24s8";
   struct pipe_resource *arr_zs = create_tex(
      screen, PIPE_TEXTURE_2D_ARRAY, PIPE_FORMAT_Z24_UNORM_S8_UINT, 32, 32, 1,
      4, 0, 0, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DEPTH_STENCIL);
   CHECK(arr_zs);
   struct pipe_box arr_box = {.x = 4, .y = 4, .z = 1, .width = 16, .height = 16, .depth = 2};
   reset_counters();
   pctx->clear_texture(pctx, arr_zs, 0, &arr_box, &packed);
   pctx->flush(pctx, NULL, 0);
   CHECK(num_texture_maps == 0 && num_gpu_cmds() >= 1);
   pipe_resource_reference(&arr_zs, NULL);
}

static void
test_compressed_sw_fallback(struct pipe_screen *screen,
                            struct pipe_context *pctx)
{
   context = "block-compressed sw fallback";
   struct pipe_resource *tex =
      create_tex(screen, PIPE_TEXTURE_2D, PIPE_FORMAT_DXT1_RGBA, 16, 16, 1, 1,
                 0, 0, PIPE_BIND_SAMPLER_VIEW);
   CHECK(tex);

   const uint8_t block[8] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
   struct pipe_box box = {.x = 0, .y = 0, .z = 0, .width = 16, .height = 16, .depth = 1};
   reset_counters();
   pctx->clear_texture(pctx, tex, 0, &box, block);
   pctx->flush(pctx, NULL, 0);

   CHECK(num_gpu_cmds() == 0);
   CHECK(num_texture_maps == 1);

   struct pipe_transfer *xfer = NULL;
   uint8_t *ptr = pctx->texture_map(pctx, tex, 0, PIPE_MAP_READ, &box, &xfer);
   CHECK(ptr && xfer);
   for (unsigned by = 0; by < 4; ++by) {
      const uint8_t *row = ptr + by * xfer->stride;
      for (unsigned bx = 0; bx < 4; ++bx)
         CHECK(memcmp(row + bx * 8, block, sizeof(block)) == 0);
   }
   pctx->texture_unmap(pctx, xfer);
   pipe_resource_reference(&tex, NULL);
}

static void
test_render_cond_and_fb_restore(struct pipe_screen *screen,
                                struct pipe_context *pctx)
{
   context = "render condition + fb restore";
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_resource *app_rt =
      create_tex(screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32, 1,
                 1, 0, 0, PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   struct pipe_resource *other =
      create_tex(screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1,
                 1, 0, 0, PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   struct pipe_resource *zs =
      create_tex(screen, PIPE_TEXTURE_2D, PIPE_FORMAT_Z24_UNORM_S8_UINT, 64, 64,
                 1, 1, 0, 0, PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW);
   CHECK(app_rt && other && zs);

   struct pipe_framebuffer_state app_fb = {
      .width = 32,
      .height = 32,
      .nr_cbufs = 1,
   };
   u_surface_default_template(&app_fb.cbufs[0], app_rt);
   pctx->set_framebuffer_state(pctx, &app_fb);

   /* An occlusion query with 0 samples passed causes conditional render to skip */
   struct pipe_query *q =
      pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   CHECK(q);
   CHECK(pctx->begin_query(pctx, q));
   CHECK(pctx->end_query(pctx, q));
   pctx->flush(pctx, NULL, 0);
   pctx->render_condition(pctx, q, false, PIPE_RENDER_COND_WAIT);

   struct pipe_surface rt_surf, zs_surf;
   u_surface_default_template(&rt_surf, other);
   u_surface_default_template(&zs_surf, zs);
   const union pipe_color_union col = {.f = {0.2f, 0.4f, 0.6f, 0.8f}};

   /* render_condition_enabled = true -> skipped (0 renders) */
   reset_counters();
   pctx->clear_render_target(pctx, &rt_surf, &col, 0, 0, 64, 64, true);
   pctx->clear_depth_stencil(pctx, &zs_surf, PIPE_CLEAR_DEPTHSTENCIL, 0.5, 7,
                             0, 0, 64, 64, true);
   pctx->flush(pctx, NULL, 0);
   CHECK(num_gpu_cmds() == 0);
   CHECK(ctx->cond_query == q);
   CHECK(ctx->framebuffer.nr_cbufs == 1 &&
         ctx->framebuffer.cbufs[0].texture == app_rt);

   /* render_condition_enabled = false -> executes and restores cond_query + fb */
   reset_counters();
   pctx->clear_render_target(pctx, &rt_surf, &col, 0, 0, 64, 64, false);
   pctx->clear_depth_stencil(pctx, &zs_surf, PIPE_CLEAR_DEPTHSTENCIL, 0.5, 7,
                             0, 0, 64, 64, false);
   pctx->flush(pctx, NULL, 0);
   CHECK(num_gpu_cmds() >= 2);
   CHECK(ctx->cond_query == q);
   CHECK(ctx->framebuffer.nr_cbufs == 1 &&
         ctx->framebuffer.cbufs[0].texture == app_rt);

   /* clear_texture always ignores render_condition and restores state */
   struct pipe_box box = {.x = 4, .y = 4, .z = 0, .width = 16, .height = 16, .depth = 1};
   const uint32_t px = 0xff112233u;
   reset_counters();
   pctx->clear_texture(pctx, other, 0, &box, &px);
   pctx->flush(pctx, NULL, 0);
   CHECK(num_renders == 1);
   CHECK(ctx->cond_query == q);
   CHECK(ctx->framebuffer.nr_cbufs == 1 &&
         ctx->framebuffer.cbufs[0].texture == app_rt);

   /* Sub-box depth-stencil clear uses clip_halfz = 1 rasterizer internally and
    * restores the caller's rasterizer state afterwards. */
   struct pipe_rasterizer_state app_rs_tmpl = {
      .cull_face = PIPE_FACE_BACK,
      .clip_halfz = 0,
   };
   void *app_rs = pctx->create_rasterizer_state(pctx, &app_rs_tmpl);
   CHECK(app_rs);
   CHECK(ctx->clear_ds_rast != NULL);
   CHECK(((struct agx_rasterizer *)ctx->clear_ds_rast)->base.clip_halfz == 1);
   pctx->bind_rasterizer_state(pctx, app_rs);

   reset_counters();
   pctx->clear_depth_stencil(pctx, &zs_surf, PIPE_CLEAR_DEPTHSTENCIL,
                             (double)0x1c1d1eu / (double)0xffffffu, 0x1f, 8, 8,
                             16, 16, false);
   pctx->flush(pctx, NULL, 0);
   CHECK(num_renders == 1);
   CHECK(!ctx->force_clear_ds_rast);
   CHECK(ctx->rast == app_rs);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->delete_rasterizer_state(pctx, app_rs);

   pctx->render_condition(pctx, NULL, false, 0);
   pctx->destroy_query(pctx, q);
   struct pipe_framebuffer_state empty_fb = {0};
   pctx->set_framebuffer_state(pctx, &empty_fb);
   pipe_resource_reference(&app_rt, NULL);
   pipe_resource_reference(&other, NULL);
   pipe_resource_reference(&zs, NULL);
}

static void
test_threaded_context(struct pipe_screen *screen)
{
   context = "threaded context clear_texture";
   struct pipe_context *tc =
      screen->context_create(screen, NULL, PIPE_CONTEXT_PREFER_THREADED);
   CHECK(tc);
   CHECK(tc->clear_texture != NULL);
   CHECK(tc->clear_render_target != NULL);
   CHECK(tc->clear_depth_stencil != NULL);

   struct pipe_resource *tex =
      create_tex(screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1,
                 1, 0, 0, PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   struct pipe_resource *zs =
      create_tex(screen, PIPE_TEXTURE_2D, PIPE_FORMAT_Z24_UNORM_S8_UINT, 64, 64,
                 1, 1, 0, 0, PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW);
   CHECK(tex && zs);

   struct pipe_box full = {.x = 0, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1};
   const uint32_t px = 0xff445566u;
   const uint64_t zsp = util_pack64_z_stencil(PIPE_FORMAT_Z24_UNORM_S8_UINT, 0.5, 42);

   reset_counters();
   tc->clear_texture(tc, tex, 0, &full, &px);
   tc->clear_texture(tc, zs, 0, &full, &zsp);
   struct pipe_surface rt_surf, zs_surf;
   u_surface_default_template(&rt_surf, tex);
   u_surface_default_template(&zs_surf, zs);
   const union pipe_color_union col = {.f = {0.1f, 0.2f, 0.3f, 1.0f}};
   tc->clear_render_target(tc, &rt_surf, &col, 4, 4, 16, 16, false);
   tc->clear_depth_stencil(tc, &zs_surf, PIPE_CLEAR_STENCIL, 0.0, 11, 4, 4, 16,
                           16, false);

   struct pipe_fence_handle *fence = NULL;
   tc->flush(tc, &fence, 0);
   CHECK(fence);
   CHECK(screen->fence_finish(screen, tc, fence, OS_TIMEOUT_INFINITE));
   screen->fence_reference(screen, &fence, NULL);
   CHECK(num_gpu_cmds() >= 2);

   pipe_resource_reference(&tex, NULL);
   pipe_resource_reference(&zs, NULL);
   tc->destroy(tc);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info = {0}, cache = {0};
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));

   const struct pipe_screen_config config = {.options = &cache,
                                             .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct agx_device *dev = agx_device(screen);
   real_submit = dev->ops.submit;
   dev->ops.submit = capture_submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   CHECK(pctx->clear_texture != NULL);
   CHECK(pctx->clear_render_target != NULL);
   CHECK(pctx->clear_depth_stencil != NULL);

   real_texture_map = pctx->texture_map;
   pctx->texture_map = counting_texture_map;

   test_color_formats(screen, pctx);
   test_depth_stencil(screen, pctx);
   test_compressed_sw_fallback(screen, pctx);
   test_render_cond_and_fb_restore(screen, pctx);

   pctx->texture_map = real_texture_map;
   pctx->destroy(pctx);

   test_threaded_context(screen);

   dev->ops.submit = real_submit;
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
