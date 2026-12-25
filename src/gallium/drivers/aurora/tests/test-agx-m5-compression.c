/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Under the no-op DRM shim with the M5 kernel's submission checks
 * (ASAHI_SHIM_CHIP=g17s-kernel, ASAHI_SHIM_M5_EXPECT_VALID=1), check which
 * private 2D colour and depth images Gallium compresses on M5
 * (agx_gen10_private_compression_allowed()), and that the renders it makes of
 * them at 1x, 2x and 4x are ones the kernel admits.
 *
 * 2x/4x Z32_FLOAT depth compresses only where the kernel reports
 * DRM_ASAHI_FEATURE_M5_DEPTH_MSAA_COMPRESSION. With
 * ASAHI_SHIM_NO_M5_MSAA_ZLS_COMPRESSION=1 the shim reports a kernel without
 * it, whose render validation refuses a single-layer multisample render with
 * compressed ZLS with EOPNOTSUPP, so a compressed multisample depth buffer
 * fails the run there. CPU transfers of compressed colour images must render
 * through their staging image too. This test does not execute GPU work or
 * compare rendered pixels.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/lib/agx_chip.h"
#include "drm-uapi/asahi_drm.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/box.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr) do { \
   if (!(expr)) { \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
      exit(1); \
   } \
} while (0)

#define SIZE 64

static struct pipe_resource *
create(struct pipe_screen *screen, enum pipe_format format, unsigned samples,
       unsigned bind)
{
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D, .format = format, .width0 = SIZE,
      .height0 = SIZE, .depth0 = 1, .array_size = 1, .nr_samples = samples,
      .nr_storage_samples = samples, .bind = bind | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res);
   return res;
}

static bool
compressed(struct pipe_resource *res)
{
   return agx_resource(res)->layout.compressed;
}

static void
flush_and_wait(struct pipe_screen *screen, struct pipe_context *pipe)
{
   struct pipe_fence_handle *fence = NULL;
   pipe->flush(pipe, &fence, 0);
   CHECK(fence);
   CHECK(screen->fence_finish(screen, pipe, fence, OS_TIMEOUT_INFINITE));
   screen->fence_reference(screen, &fence, NULL);
}

/* Clear a colour and depth attachment of this sample count in one render,
 * then load both and draw a depth-tested triangle into them in a second. */
static void
render(struct pipe_screen *screen, struct pipe_context *pipe,
       struct pipe_resource *colour, struct pipe_resource *depth)
{
   struct pipe_framebuffer_state fb = {
      .width = SIZE, .height = SIZE, .layers = 1, .nr_cbufs = 1,
      .samples = colour->nr_samples,
      .cbufs[0] = {.texture = colour, .format = colour->format},
      .zsbuf = {.texture = depth, .format = depth->format},
   };
   pipe->set_framebuffer_state(pipe, &fb);

   const union pipe_color_union clear = {.f = {0.25f, 0.5f, 0.75f, 1.0f}};
   pipe->clear(pipe, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, 0x1, 0, NULL,
               &clear, 0.5, 0);
   flush_and_wait(screen, pipe);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES, .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);
   flush_and_wait(screen, pipe);

   struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
}

/* Map a compressed image for writing, then for reading. Both copy through a
 * linear staging image. The staging view of an SNORM format is SINT, so that
 * copy reinterprets the format; it must still be a render, not a CPU copy
 * that maps the image again.
 */
static void
transfer(struct pipe_screen *screen, struct pipe_context *pipe,
         enum pipe_format format)
{
   struct pipe_resource *res =
      create(screen, format, 1, PIPE_BIND_RENDER_TARGET);
   CHECK(compressed(res));

   struct pipe_box box;
   u_box_2d(0, 0, SIZE, SIZE, &box);
   struct pipe_transfer *transfer;
   void *map = pipe->texture_map(pipe, res, 0, PIPE_MAP_WRITE, &box, &transfer);
   CHECK(map);
   memset(map, 0, transfer->stride * SIZE);
   pipe->texture_unmap(pipe, transfer);
   flush_and_wait(screen, pipe);
   CHECK(compressed(res));

   CHECK(pipe->texture_map(pipe, res, 0, PIPE_MAP_READ, &box, &transfer));
   pipe->texture_unmap(pipe, transfer);
   flush_and_wait(screen, pipe);
   CHECK(compressed(res));
   pipe_resource_reference(&res, NULL);
}

int
main(void)
{
   const char *chip = getenv("ASAHI_SHIM_CHIP");
   const bool is_g18g = chip && !strcmp(chip, "g18g");
   CHECK(is_g18g || (chip && !strncmp(chip, "g17s", 4)));
   const char *no_msaa_zls = getenv("ASAHI_SHIM_NO_M5_MSAA_ZLS_COMPRESSION");
   const bool msaa_zls_expected = !(no_msaa_zls && !strcmp(no_msaa_zls, "1"));

   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {.options = &options,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   const struct agx_device *dev = agx_device(screen);
   CHECK(is_g18g ? agx_chip_is_agx3d(dev->chip) : agx_chip_g17_m5(dev->chip));
   const bool msaa_zls =
      dev->params.features & DRM_ASAHI_FEATURE_M5_DEPTH_MSAA_COMPRESSION;
   if (!is_g18g)
      CHECK(msaa_zls == msaa_zls_expected);

   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   /* A passthrough vertex shader, a fragment shader writing the
    * interpolated colour and a full-screen triangle, drawn with the depth
    * test on. */
   const float vertices[3][8] = {
      {-1, -1, 0.25f, 1, 1, 0, 0, 1},
      { 3, -1, 0.25f, 1, 0, 1, 0, 1},
      {-1,  3, 0.25f, 1, 0, 0, 1, 1},
   };
   struct pipe_resource *buffer = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(vertices));
   CHECK(buffer);
   pipe_buffer_write(pipe, buffer, 0, sizeof(vertices), vertices);
   struct pipe_vertex_buffer vertex_buffer = {.buffer.resource = buffer};
   pipe->set_vertex_buffers(pipe, 1, &vertex_buffer);
   struct pipe_vertex_element elements[2] = {
      {.src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 32},
      {.src_offset = 16, .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
       .src_stride = 32},
   };
   void *vertex_elements = pipe->create_vertex_elements_state(pipe, 2, elements);
   CHECK(vertex_elements);
   pipe->bind_vertex_elements_state(pipe, vertex_elements);
   const enum tgsi_semantic semantics[] = {TGSI_SEMANTIC_POSITION,
                                           TGSI_SEMANTIC_GENERIC};
   const unsigned indices[] = {0, 0};
   void *vs = util_make_vertex_passthrough_shader(pipe, 2, semantics, indices,
                                                  false);
   void *fs = util_make_fragment_cloneinput_shader(
      pipe, 1, TGSI_SEMANTIC_GENERIC, TGSI_INTERPOLATE_PERSPECTIVE);
   CHECK(vs && fs);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   struct pipe_blend_state blend = {0};
   blend.rt[0].colormask = PIPE_MASK_RGBA;
   void *blend_state = pipe->create_blend_state(pipe, &blend);
   struct pipe_depth_stencil_alpha_state zsa = {
      .depth_enabled = true, .depth_writemask = true,
      .depth_func = PIPE_FUNC_LESS,
   };
   void *zsa_state = pipe->create_depth_stencil_alpha_state(pipe, &zsa);
   struct pipe_rasterizer_state raster = {
      .front_ccw = true, .depth_clip_near = true, .depth_clip_far = true,
      .clip_halfz = true, .multisample = true,
   };
   void *raster_state = pipe->create_rasterizer_state(pipe, &raster);
   CHECK(blend_state && zsa_state && raster_state);
   pipe->bind_blend_state(pipe, blend_state);
   pipe->bind_depth_stencil_alpha_state(pipe, zsa_state);
   pipe->bind_rasterizer_state(pipe, raster_state);
   pipe->set_sample_mask(pipe, ~0);
   struct pipe_viewport_state viewport = {
      .scale = {SIZE / 2, SIZE / 2, 1}, .translate = {SIZE / 2, SIZE / 2, 0},
   };
   pipe->set_viewport_states(pipe, 0, 1, &viewport);

   if (is_g18g) {
      /* On G18G, 1x Z32_FLOAT, Z16_UNORM (2D), and S8_UINT compress, while
       * multi-layer Z16_UNORM and multisample depth/stencil stay plain. */
      struct pipe_resource *colour =
         create(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 1, PIPE_BIND_RENDER_TARGET);
      struct pipe_resource *z32 =
         create(screen, PIPE_FORMAT_Z32_FLOAT, 1, PIPE_BIND_DEPTH_STENCIL);
      struct pipe_resource *z16 =
         create(screen, PIPE_FORMAT_Z16_UNORM, 1, PIPE_BIND_DEPTH_STENCIL);
      struct pipe_resource *s8 =
         create(screen, PIPE_FORMAT_S8_UINT, 1, PIPE_BIND_DEPTH_STENCIL);
      struct pipe_resource *z32_ms =
         create(screen, PIPE_FORMAT_Z32_FLOAT, 4, PIPE_BIND_DEPTH_STENCIL);
      struct pipe_resource *s8_ms =
         create(screen, PIPE_FORMAT_S8_UINT, 4, PIPE_BIND_DEPTH_STENCIL);
      CHECK(compressed(z32));
      CHECK(compressed(z16));
      CHECK(compressed(s8));
      CHECK(!compressed(z32_ms));
      CHECK(!compressed(s8_ms));
      render(screen, pipe, colour, z32);
      render(screen, pipe, colour, z16);
      render(screen, pipe, colour, s8);

      /* Upload + readback through G18G 1x compressed S8_UINT (PBE write). */
      struct pipe_box sbox;
      u_box_2d(0, 0, SIZE, SIZE, &sbox);
      struct pipe_transfer *sxfer = NULL;
      void *smap = pipe->texture_map(pipe, s8, 0, PIPE_MAP_WRITE, &sbox, &sxfer);
      CHECK(smap);
      memset(smap, 0x5a, sxfer->stride * SIZE);
      pipe->texture_unmap(pipe, sxfer);
      flush_and_wait(screen, pipe);
      CHECK(compressed(s8));
      pipe_resource_reference(&s8_ms, NULL);

      struct pipe_resource arr_t = {
         .target = PIPE_TEXTURE_2D_ARRAY, .format = PIPE_FORMAT_Z32_FLOAT,
         .width0 = SIZE, .height0 = SIZE, .depth0 = 1, .array_size = 4,
         .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *arr = screen->resource_create(screen, &arr_t);
      CHECK(arr && compressed(arr));
      struct pipe_resource cube_t = arr_t;
      cube_t.target = PIPE_TEXTURE_CUBE;
      cube_t.array_size = 6;
      struct pipe_resource *cube = screen->resource_create(screen, &cube_t);
      CHECK(cube && compressed(cube));

      /* Multi-layer Z16_UNORM stays plain on G18G so agx_g18_layered_d16_native()
       * keeps admitting layered D16 cube-array renders (e.g. 64x64x18). */
      struct pipe_resource z16_arr_t = arr_t;
      z16_arr_t.format = PIPE_FORMAT_Z16_UNORM;
      struct pipe_resource *z16_arr = screen->resource_create(screen, &z16_arr_t);
      CHECK(z16_arr && !compressed(z16_arr));

      struct pipe_resource ca_col_t = {
         .target = PIPE_TEXTURE_CUBE_ARRAY, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 18,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource ca_z16_t = {
         .target = PIPE_TEXTURE_CUBE_ARRAY, .format = PIPE_FORMAT_Z16_UNORM,
         .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 18,
         .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource ca_z32_t = ca_z16_t;
      ca_z32_t.format = PIPE_FORMAT_Z32_FLOAT;
      struct pipe_resource *ca_col = screen->resource_create(screen, &ca_col_t);
      struct pipe_resource *ca_z16 = screen->resource_create(screen, &ca_z16_t);
      struct pipe_resource *ca_z32 = screen->resource_create(screen, &ca_z32_t);
      CHECK(ca_col && ca_z16 && !compressed(ca_z16) && ca_z32 && compressed(ca_z32));

      struct pipe_framebuffer_state lfb = {
         .width = 64, .height = 64, .layers = 18, .nr_cbufs = 1,
         .cbufs[0] = {.texture = ca_col, .format = ca_col->format,
                      .first_layer = 0, .last_layer = 17},
         .zsbuf = {.texture = ca_z16, .format = ca_z16->format,
                   .first_layer = 0, .last_layer = 17},
      };
      union pipe_color_union clear_col = {.f = {0.25f, 0.5f, 0.75f, 1.0f}};
      pipe->set_framebuffer_state(pipe, &lfb);
      pipe->clear(pipe, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, 0xf, 0, NULL,
                  &clear_col, 1.0, 0);
      flush_and_wait(screen, pipe);

      lfb.zsbuf.texture = ca_z32;
      lfb.zsbuf.format = ca_z32->format;
      pipe->set_framebuffer_state(pipe, &lfb);
      pipe->clear(pipe, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, 0xf, 0, NULL,
                  &clear_col, 1.0, 0);
      flush_and_wait(screen, pipe);
      pipe->set_framebuffer_state(pipe, &(struct pipe_framebuffer_state){0});

      printf("%s: 1x Z32F/Z16(2D)/S8 compressed, multi-layer Z16/4x plain\n", chip);

      pipe_resource_reference(&ca_z32, NULL);
      pipe_resource_reference(&ca_z16, NULL);
      pipe_resource_reference(&ca_col, NULL);
      pipe_resource_reference(&z16_arr, NULL);
      pipe_resource_reference(&cube, NULL);
      pipe_resource_reference(&arr, NULL);
      pipe_resource_reference(&z32_ms, NULL);
      pipe_resource_reference(&s8, NULL);
      pipe_resource_reference(&z16, NULL);
      pipe_resource_reference(&z32, NULL);
      pipe_resource_reference(&colour, NULL);
      pipe->bind_vs_state(pipe, NULL);
      pipe->bind_fs_state(pipe, NULL);
      pipe->bind_vertex_elements_state(pipe, NULL);
      pipe->bind_blend_state(pipe, NULL);
      pipe->bind_depth_stencil_alpha_state(pipe, NULL);
      pipe->bind_rasterizer_state(pipe, NULL);
      pipe->set_vertex_buffers(pipe, 0, NULL);
      pipe->delete_vs_state(pipe, vs);
      pipe->delete_fs_state(pipe, fs);
      pipe->delete_vertex_elements_state(pipe, vertex_elements);
      pipe->delete_blend_state(pipe, blend_state);
      pipe->delete_depth_stencil_alpha_state(pipe, zsa_state);
      pipe->delete_rasterizer_state(pipe, raster_state);
      pipe_resource_reference(&buffer, NULL);
      pipe->destroy(pipe);
      screen->destroy(screen);
      close(fd);
      return 0;
   }

   static const unsigned sample_counts[] = {1, 2, 4};
   for (unsigned i = 0; i < ARRAY_SIZE(sample_counts); ++i) {
      const unsigned samples = sample_counts[i];
      struct pipe_resource *colour =
         create(screen, PIPE_FORMAT_R8G8B8A8_UNORM, samples,
                PIPE_BIND_RENDER_TARGET);
      struct pipe_resource *z32 =
         create(screen, PIPE_FORMAT_Z32_FLOAT, samples,
                PIPE_BIND_DEPTH_STENCIL);
      struct pipe_resource *z16 =
         create(screen, PIPE_FORMAT_Z16_UNORM, samples,
                PIPE_BIND_DEPTH_STENCIL);

      /* Colour compresses at every sample count. Z32_FLOAT compresses at 1x,
       * and at 2x/4x only where the kernel admits compressed multisample
       * ZLS. Z16_UNORM compresses at 1x only. */
      CHECK(compressed(colour));
      CHECK(compressed(z32) == (samples == 1 || msaa_zls));
      CHECK(compressed(z16) == (samples == 1));

      render(screen, pipe, colour, z32);
      render(screen, pipe, colour, z16);
      printf("%s: %ux colour %s, Z32_FLOAT %s, Z16_UNORM %s\n", chip, samples,
             compressed(colour) ? "compressed" : "plain",
             compressed(z32) ? "compressed" : "plain",
             compressed(z16) ? "compressed" : "plain");

      pipe_resource_reference(&colour, NULL);
      pipe_resource_reference(&z32, NULL);
      pipe_resource_reference(&z16, NULL);
   }

   /* R11G11B10_FLOAT compresses at 1x on Gen10 (M5) and stays plain at 2x/4x. */
   for (unsigned i = 0; i < ARRAY_SIZE(sample_counts); ++i) {
      const unsigned samples = sample_counts[i];
      struct pipe_resource *r11 =
         create(screen, PIPE_FORMAT_R11G11B10_FLOAT, samples,
                PIPE_BIND_RENDER_TARGET);
      struct pipe_resource *z32 =
         create(screen, PIPE_FORMAT_Z32_FLOAT, samples,
                PIPE_BIND_DEPTH_STENCIL);
      CHECK(compressed(r11) == (samples == 1));
      render(screen, pipe, r11, z32);
      pipe_resource_reference(&r11, NULL);
      pipe_resource_reference(&z32, NULL);
   }

   static const enum pipe_format transfer_formats[] = {
      PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R11G11B10_FLOAT,
      PIPE_FORMAT_R8_SNORM,       PIPE_FORMAT_R8G8_SNORM,
      PIPE_FORMAT_R8G8B8A8_SNORM, PIPE_FORMAT_R8G8B8X8_SNORM,
      PIPE_FORMAT_R16_SNORM,      PIPE_FORMAT_R16G16_SNORM,
      PIPE_FORMAT_R16G16B16A16_SNORM,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(transfer_formats); ++i)
      transfer(screen, pipe, transfer_formats[i]);

   /* 16-byte RGBA32 formats compress at 1x on 2D (single-level and mipmapped)
    * and stay plain at 2x/4x and on 2D arrays / 3D. */
   static const enum pipe_format formats_16b[] = {
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_SINT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(formats_16b); ++i) {
      struct pipe_resource templ16 = {
         .target = PIPE_TEXTURE_2D, .format = formats_16b[i],
         .width0 = SIZE, .height0 = SIZE, .depth0 = 1, .array_size = 1,
         .last_level = 2,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *r16 = screen->resource_create(screen, &templ16);
      CHECK(r16 && compressed(r16));
      if (formats_16b[i] == PIPE_FORMAT_R32G32B32A32_FLOAT) {
         struct pipe_resource *z32 =
            create(screen, PIPE_FORMAT_Z32_FLOAT, 1, PIPE_BIND_DEPTH_STENCIL);
         render(screen, pipe, r16, z32);
         pipe_resource_reference(&z32, NULL);
      }
      pipe_resource_reference(&r16, NULL);

      templ16.last_level = 0;
      templ16.nr_samples = templ16.nr_storage_samples = 4;
      r16 = screen->resource_create(screen, &templ16);
      CHECK(r16 && !compressed(r16));
      pipe_resource_reference(&r16, NULL);

      templ16.nr_samples = templ16.nr_storage_samples = 1;
      templ16.target = PIPE_TEXTURE_2D_ARRAY;
      templ16.array_size = 2;
      r16 = screen->resource_create(screen, &templ16);
      CHECK(r16 && !compressed(r16));
      pipe_resource_reference(&r16, NULL);
   }

   /* Expanded Gen10 MSAA color formats (matching agx_pbe_agx3_2d_multisample_pack). */
   static const enum pipe_format msaa_extra[] = {
      PIPE_FORMAT_R8G8B8A8_SNORM,
      PIPE_FORMAT_R10G10B10A2_UNORM,
      PIPE_FORMAT_B10G10R10A2_UNORM,
      PIPE_FORMAT_R16G16_FLOAT,
      PIPE_FORMAT_R32_FLOAT,
      PIPE_FORMAT_R16G16B16A16_UNORM,
      PIPE_FORMAT_R16G16B16A16_SNORM,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(msaa_extra); ++i) {
      struct pipe_resource *ms =
         create(screen, msaa_extra[i], 4, PIPE_BIND_RENDER_TARGET);
      struct pipe_resource *z32 =
         create(screen, PIPE_FORMAT_Z32_FLOAT, 4, PIPE_BIND_DEPTH_STENCIL);
      CHECK(compressed(ms));
      render(screen, pipe, ms, z32);
      pipe_resource_reference(&ms, NULL);
      pipe_resource_reference(&z32, NULL);
   }

   /* Mipmapped 2D, 2D arrays (single-level and mipmapped), cubemaps (staying
    * compressed when bound as a cube sampler view), and single-level 3D volumes
    * compress on Gen10 (AGX3C) and pass render + transfer submission checks. */
   {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = SIZE, .height0 = SIZE, .depth0 = 1, .array_size = 1,
         .last_level = 3,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *mip2d = screen->resource_create(screen, &templ);
      CHECK(mip2d && compressed(mip2d));
      struct pipe_framebuffer_state fb = {
         .width = SIZE / 2, .height = SIZE / 2, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = mip2d, .format = mip2d->format, .level = 1},
      };
      pipe->set_framebuffer_state(pipe, &fb);
      const union pipe_color_union c = {.f = {0.1f, 0.2f, 0.3f, 1.0f}};
      pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0x1, 0, NULL, &c, 0.0, 0);
      flush_and_wait(screen, pipe);
      struct pipe_framebuffer_state none = {0};
      pipe->set_framebuffer_state(pipe, &none);
      CHECK(compressed(mip2d));
      pipe_resource_reference(&mip2d, NULL);

      /* Mipmapped 2D filtered-mipmap formats stay plain on Gen10 (AGX3C) so
       * agx_generate_mipmap_sampled() keeps its single-batch compute path. */
      struct pipe_resource mip_r11_templ = templ;
      mip_r11_templ.format = PIPE_FORMAT_R11G11B10_FLOAT;
      struct pipe_resource *mip_r11 =
         screen->resource_create(screen, &mip_r11_templ);
      CHECK(mip_r11 && !compressed(mip_r11));
      pipe_resource_reference(&mip_r11, NULL);

      templ.target = PIPE_TEXTURE_2D_ARRAY;
      templ.array_size = 4;
      templ.last_level = 2;
      struct pipe_resource *arr = screen->resource_create(screen, &templ);
      CHECK(arr && compressed(arr));
      fb = (struct pipe_framebuffer_state){
         .width = SIZE / 2, .height = SIZE / 2, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = arr, .format = arr->format, .level = 1,
                      .first_layer = 2, .last_layer = 2},
      };
      pipe->set_framebuffer_state(pipe, &fb);
      pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0x1, 0, NULL, &c, 0.0, 0);
      flush_and_wait(screen, pipe);
      pipe->set_framebuffer_state(pipe, &none);
      struct pipe_box abox;
      u_box_2d(0, 0, SIZE, SIZE, &abox);
      abox.z = 1;
      struct pipe_transfer *xfer = NULL;
      void *amap = pipe->texture_map(pipe, arr, 0, PIPE_MAP_WRITE, &abox, &xfer);
      CHECK(amap);
      memset(amap, 0x7f, xfer->stride * SIZE);
      pipe->texture_unmap(pipe, xfer);
      flush_and_wait(screen, pipe);
      CHECK(compressed(arr));
      pipe_resource_reference(&arr, NULL);

      templ.target = PIPE_TEXTURE_CUBE;
      templ.array_size = 6;
      templ.last_level = 2;
      struct pipe_resource *cube = screen->resource_create(screen, &templ);
      CHECK(cube && compressed(cube));
      fb = (struct pipe_framebuffer_state){
         .width = SIZE, .height = SIZE, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = cube, .format = cube->format,
                      .first_layer = 3, .last_layer = 3},
      };
      pipe->set_framebuffer_state(pipe, &fb);
      pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0x1, 0, NULL, &c, 0.0, 0);
      flush_and_wait(screen, pipe);
      pipe->set_framebuffer_state(pipe, &none);
      struct pipe_sampler_view sv_tmpl = {
         .format = cube->format,
         .target = PIPE_TEXTURE_CUBE,
         .swizzle_r = PIPE_SWIZZLE_X, .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z, .swizzle_a = PIPE_SWIZZLE_W,
         .u.tex = {.first_level = 0, .last_level = 2,
                   .first_layer = 0, .last_layer = 5},
      };
      struct pipe_sampler_view *sv =
         pipe->create_sampler_view(pipe, cube, &sv_tmpl);
      CHECK(sv);
      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 1, 0, &sv);
      /* Gen10 samples compressed cubemaps natively without decompressing. */
      CHECK(compressed(cube));
      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
      pipe_sampler_view_reference(&sv, NULL);
      pipe_resource_reference(&cube, NULL);

      templ.target = PIPE_TEXTURE_3D;
      templ.array_size = 1;
      templ.depth0 = 4;
      templ.last_level = 0;
      struct pipe_resource *vol = screen->resource_create(screen, &templ);
      CHECK(vol && compressed(vol));
      fb = (struct pipe_framebuffer_state){
         .width = SIZE, .height = SIZE, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = vol, .format = vol->format,
                      .first_layer = 1, .last_layer = 1},
      };
      pipe->set_framebuffer_state(pipe, &fb);
      pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0x1, 0, NULL, &c, 0.0, 0);
      flush_and_wait(screen, pipe);
      pipe->set_framebuffer_state(pipe, &none);
      CHECK(compressed(vol));
      pipe_resource_reference(&vol, NULL);

      /* Mipmapped 3D and R11G11B10_FLOAT 3D stay plain. */
      templ.last_level = 1;
      struct pipe_resource *vol_mip = screen->resource_create(screen, &templ);
      CHECK(vol_mip && !compressed(vol_mip));
      pipe_resource_reference(&vol_mip, NULL);

      templ.last_level = 0;
      templ.format = PIPE_FORMAT_R11G11B10_FLOAT;
      struct pipe_resource *vol_r11 = screen->resource_create(screen, &templ);
      CHECK(vol_r11 && !compressed(vol_r11));
      pipe_resource_reference(&vol_r11, NULL);
   }

   /* Depth arrays, depth cubemaps, and S8 stencil (standalone and separated
    * from Z32_FLOAT_S8X24_UINT) compress at 1x on Gen10 (AGX3C); 2x/4x stencil compresses
    * only when the kernel reports both MSAA depth and stencil compression. */
   {
      const bool msaa_stencil_zls =
         msaa_zls &&
         (dev->params.features & DRM_ASAHI_FEATURE_M5_STENCIL_MSAA_COMPRESSION);

      struct pipe_resource dtempl = {
         .target = PIPE_TEXTURE_2D_ARRAY, .format = PIPE_FORMAT_Z32_FLOAT,
         .width0 = SIZE, .height0 = SIZE, .depth0 = 1, .array_size = 4,
         .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *darr = screen->resource_create(screen, &dtempl);
      CHECK(darr && compressed(darr));
      pipe_resource_reference(&darr, NULL);

      dtempl.target = PIPE_TEXTURE_CUBE;
      dtempl.array_size = 6;
      struct pipe_resource *dcube = screen->resource_create(screen, &dtempl);
      CHECK(dcube && compressed(dcube));
      pipe_resource_reference(&dcube, NULL);

      dtempl.target = PIPE_TEXTURE_2D;
      dtempl.array_size = 1;
      dtempl.format = PIPE_FORMAT_S8_UINT;
      struct pipe_resource *s8 = screen->resource_create(screen, &dtempl);
      CHECK(s8 && compressed(s8));
      struct pipe_box sbox;
      u_box_2d(0, 0, SIZE, SIZE, &sbox);
      struct pipe_transfer *sxfer = NULL;
      void *smap = pipe->texture_map(pipe, s8, 0, PIPE_MAP_WRITE, &sbox, &sxfer);
      CHECK(smap);
      memset(smap, 0x5a, sxfer->stride * SIZE);
      pipe->texture_unmap(pipe, sxfer);
      flush_and_wait(screen, pipe);
      CHECK(compressed(s8));
      pipe_resource_reference(&s8, NULL);

      for (unsigned i = 0; i < ARRAY_SIZE(sample_counts); ++i) {
         const unsigned samples = sample_counts[i];
         struct pipe_resource *zs =
            create(screen, PIPE_FORMAT_Z32_FLOAT_S8X24_UINT, samples,
                   PIPE_BIND_DEPTH_STENCIL);
         struct agx_resource *azs = agx_resource(zs);
         CHECK(azs->separate_stencil != NULL);
         CHECK(compressed(zs) == (samples == 1 || msaa_zls));
         CHECK(azs->separate_stencil->layout.compressed ==
               (samples == 1 || msaa_stencil_zls));
         struct pipe_resource *col =
            create(screen, PIPE_FORMAT_R8G8B8A8_UNORM, samples,
                   PIPE_BIND_RENDER_TARGET);
         render(screen, pipe, col, zs);
         pipe_resource_reference(&col, NULL);
         pipe_resource_reference(&zs, NULL);
      }

      /* Mipmapped depth and sub-16px targets stay plain. */
      dtempl.format = PIPE_FORMAT_Z32_FLOAT;
      dtempl.last_level = 1;
      struct pipe_resource *dmip = screen->resource_create(screen, &dtempl);
      CHECK(dmip && !compressed(dmip));
      pipe_resource_reference(&dmip, NULL);

      dtempl.last_level = 0;
      dtempl.width0 = dtempl.height0 = 8;
      struct pipe_resource *dtiny = screen->resource_create(screen, &dtempl);
      CHECK(dtiny && !compressed(dtiny));
      pipe_resource_reference(&dtiny, NULL);

      struct pipe_resource tiny_color = {
         .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 8, .height0 = 8, .depth0 = 1, .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *ctiny = screen->resource_create(screen, &tiny_color);
      CHECK(ctiny && !compressed(ctiny));
      pipe_resource_reference(&ctiny, NULL);
   }

   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_fs_state(pipe, fs);
   pipe->bind_blend_state(pipe, NULL);
   pipe->delete_blend_state(pipe, blend_state);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_depth_stencil_alpha_state(pipe, zsa_state);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, raster_state);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_vertex_elements_state(pipe, vertex_elements);
   pipe->set_vertex_buffers(pipe, 0, NULL);
   pipe_resource_reference(&buffer, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   printf("%s: M5 compression policy ok (multisample ZLS %s)\n", chip,
          msaa_zls ? "admitted" : "refused");
   return 0;
}
