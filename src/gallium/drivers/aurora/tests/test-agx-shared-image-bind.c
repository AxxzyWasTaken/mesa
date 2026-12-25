/* Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

/* A compressed image shared through a dma-buf has to stay on that buffer when
 * it is bound in a way that compression does not support: as a writable shader
 * image, or through a view of another channel class. A driver that moves it to
 * a buffer of its own loses every later write for the other users of the
 * dma-buf (issue 3527).
 *
 * Do one such bind on an image this screen allocated and on one it imported.
 * The image has to keep its BO, layout and modifier, and the batch has to
 * decompress it in place before it uses uncompressed descriptors of the same
 * BO. Runs under the no-op DRM shim, so no GPU work is executed.
 *
 * usage: asahi-shared-image-bind <bind>
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/genxml/agx_pack.h"
#include "aurora/libagx/compression.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/dma-buf.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/format/u_format.h"
#include "util/libsync.h"
#include "util/u_inlines.h"
#include "util/u_sampler.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"
#include "libagx_shaders.h"

#define SIZE 256

static const char *test_case;

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, test_case,     \
                 #expr);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

/* The shim's dma-bufs are plain files. Give them idle fences, so that batches
 * using a shared BO are submitted, and count the submissions. */
static unsigned submits;

int
drmIoctl(int fd, unsigned long request, void *arg)
{
   switch (request) {
   case DMA_BUF_IOCTL_EXPORT_SYNC_FILE:
      ((struct dma_buf_export_sync_file *)arg)->fd =
         open("/dev/null", O_RDWR | O_CLOEXEC);
      return 0;
   case SYNC_IOC_FILE_INFO:
      ((struct sync_file_info *)arg)->status = 1;
      return 0;
   case DMA_BUF_IOCTL_IMPORT_SYNC_FILE:
   case DMA_BUF_IOCTL_SYNC:
      return 0;
   case DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD:
      ((struct drm_syncobj_handle *)arg)->fd =
         open("/dev/null", O_RDWR | O_CLOEXEC);
      return 0;
   default:
      break;
   }

   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

   if (request == DRM_IOCTL_ASAHI_SUBMIT) {
      CHECK(ret == 0);
      submits++;
   }
   return ret;
}

/* The shim does not implement PRIME_FD_TO_HANDLE. */
static int import_fd = -1;
static uint32_t import_handle;

int
drmPrimeFDToHandle(int fd, int prime_fd, uint32_t *handle)
{
   (void)fd;
   if (prime_fd < 0 || prime_fd != import_fd) {
      errno = ENOENT;
      return -1;
   }

   *handle = import_handle;
   return 0;
}

static struct pipe_resource *
create_shared(struct pipe_screen *screen)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SHARED | PIPE_BIND_RENDER_TARGET |
              PIPE_BIND_SAMPLER_VIEW,
   };
   const uint64_t modifier = DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED;

   return screen->resource_create_with_modifiers(screen, &templ, &modifier, 1);
}

/* Import a dma-buf that holds an image like @like. */
static struct pipe_resource *
import_shared(struct pipe_screen *screen, const struct pipe_resource *like)
{
   const struct ail_layout *layout =
      &agx_resource((struct pipe_resource *)like)->layout;
   struct drm_asahi_gem_create gem = {
      .size = align64(layout->size_B, AIL_PAGESIZE),
   };
   CHECK(!drmIoctl(agx_device(screen)->fd, DRM_IOCTL_ASAHI_GEM_CREATE, &gem));

   FILE *file = tmpfile();
   CHECK(file && !ftruncate(fileno(file), gem.size));
   import_fd = fileno(file);
   import_handle = gem.handle;

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = like->format,
      .width0 = like->width0,
      .height0 = like->height0,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct winsys_handle handle = {
      .type = WINSYS_HANDLE_TYPE_FD,
      .handle = import_fd,
      .stride = ail_get_wsi_stride_B(layout, 0),
      .modifier = DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
   };
   struct pipe_resource *prsc = screen->resource_from_handle(
      screen, &templ, &handle, PIPE_HANDLE_USAGE_FRAMEBUFFER_WRITE);

   import_fd = -1;
   fclose(file);
   return prsc;
}

static const void *
pool_lookup(struct agx_pool *pool, uint64_t addr, size_t len)
{
   util_dynarray_foreach(&pool->bos, struct agx_bo *, it) {
      struct agx_bo *bo = *it;
      if (addr >= bo->va->addr && addr + len <= bo->va->addr + bo->size)
         return (const uint8_t *)agx_bo_map(bo) + (addr - bo->va->addr);
   }
   return NULL;
}

/* Count the decompressions of @rsrc that @batch recorded, by their arguments.
 * On AGX2, also check that they copy the image onto itself. */
static unsigned
count_decompress(struct agx_batch *batch, struct agx_resource *rsrc, bool agx2)
{
   const uint64_t base = agx_map_gpu(rsrc);
   const uint64_t metadata = base + rsrc->layout.metadata_offset_B;
   const uint64_t tile = ail_tile_mode_uncompressed(rsrc->layout.format);
   const size_t size = agx2 ? sizeof(struct libagx_decompress_args)
                            : sizeof(struct libagx_agx3_decompress_args);
   unsigned count = 0;

   util_dynarray_foreach(&batch->pool.bos, struct agx_bo *, it) {
      struct agx_bo *bo = *it;
      const uint8_t *data = agx_bo_map(bo);
      const size_t used = bo == batch->pool.transient_bo
                             ? batch->pool.transient_offset
                             : bo->size;

      for (size_t offs = 0; offs + size <= used; offs += 4) {
         if (!agx2) {
            struct libagx_agx3_decompress_args args;
            memcpy(&args, data + offs, sizeof(args));
            count += args.metadata == metadata && args.body == base &&
                     args.tile_uncompressed == tile;
            continue;
         }

         struct libagx_decompress_args args;
         memcpy(&args, data + offs, sizeof(args));
         if (args.metadata != metadata || args.tile_uncompressed != tile)
            continue;

         CHECK(args.metadata_width_tl == SIZE / 16);
         CHECK(args.metadata_height_tl == SIZE / 16);

         const struct libagx_decompress_images *images =
            pool_lookup(&batch->pool, args.images, sizeof(*images));
         CHECK(images);
         agx_unpack(NULL, &images->compressed, TEXTURE, src);
         agx_unpack(NULL, &images->uncompressed, PBE, dst);
         CHECK(src.address == base && src.compressed && src.extended);
         CHECK(src.acceleration_buffer == metadata);
         CHECK(src.channels == AGX_CHANNELS_R8G8B8A8);
         CHECK(dst.buffer == base && !dst.compressed && !dst.extended);
         CHECK(dst.channels == AGX_CHANNELS_R8G8B8A8);
         count++;
      }
   }

   return count;
}

static void
check_texture(const void *desc, struct agx_resource *rsrc, bool compressed)
{
   CHECK(desc);
   agx_unpack(NULL, desc, TEXTURE, tex);
   CHECK(tex.address == agx_map_gpu(rsrc) && tex.layout == AGX_LAYOUT_GPU);
   CHECK(tex.compressed == compressed && tex.extended == compressed);
   if (compressed)
      CHECK(tex.acceleration_buffer ==
            agx_map_gpu(rsrc) + rsrc->layout.metadata_offset_B);
}

static void
check_uncompressed_pbe(const void *desc, struct agx_resource *rsrc)
{
   CHECK(desc);
   agx_unpack(NULL, desc, PBE, pbe);
   CHECK(pbe.buffer == agx_map_gpu(rsrc) && pbe.layout == AGX_LAYOUT_GPU);
   CHECK(!pbe.compressed && !pbe.extended);
}

/* Descriptor @index from the end of the compute shader's table (AGX2). */
static const void *
compute_descriptor(struct agx_batch *batch, unsigned index)
{
   const unsigned count = batch->texture_count[MESA_SHADER_COMPUTE];
   const uint64_t table =
      batch->stage_uniforms[MESA_SHADER_COMPUTE].texture_base;

   CHECK(index < count);
   return pool_lookup(&batch->pool,
                      table + (count - 1 - index) * AGX_TEXTURE_LENGTH,
                      AGX_TEXTURE_LENGTH);
}

static nir_builder
begin_cs(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

static void *
end_cs(struct pipe_context *pctx, nir_builder *b, nir_def *result)
{
   if (result) {
      b->shader->info.num_ssbos = 1;
      nir_store_ssbo(b, nir_channel(b, result, 0), nir_imm_int(b, 0),
                     nir_imm_int(b, 0), .write_mask = 0x1, .align_mul = 4);
   }

   const struct pipe_compute_state state = {
      .ir_type = PIPE_SHADER_IR_NIR,
      .prog = b->shader,
   };
   void *cso = pctx->create_compute_state(pctx, &state);
   CHECK(cso);
   return cso;
}

static void *
create_image_cs(struct pipe_context *pctx, enum pipe_format format, bool store)
{
   nir_builder b = begin_cs(store ? "image store" : "image load");
   nir_def *zero = nir_imm_int(&b, 0), *result = NULL;
   nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);

   b.shader->info.num_images = 1;
   BITSET_SET(b.shader->info.images_used, 0);

   if (store) {
      nir_image_store(&b, zero, coord, zero, nir_imm_vec4(&b, 1, 0, 0, 1),
                      zero, .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
                      .access = ACCESS_NON_READABLE,
                      .src_type = nir_type_float32);
   } else {
      result = nir_image_load(&b, 4, 32, zero, coord, zero, zero,
                              .image_dim = GLSL_SAMPLER_DIM_2D,
                              .format = format,
                              .access = ACCESS_NON_WRITEABLE,
                              .dest_type = util_format_is_pure_uint(format)
                                              ? nir_type_uint32
                                              : nir_type_float32);
   }
   return end_cs(pctx, &b, result);
}

static void *
create_fetch_cs(struct pipe_context *pctx)
{
   nir_builder b = begin_cs("texel fetch");
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);

   b.shader->info.num_textures = 1;
   BITSET_SET(b.shader->info.textures_used, 0);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_uint32;
   tex->src[0] =
      nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_ivec2(&b, 0, 0));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   return end_cs(pctx, &b, &tex->def);
}

static struct agx_batch *
dispatch(struct pipe_context *pctx, void *cso, struct pipe_resource *result)
{
   const struct pipe_shader_buffer ssbo = {
      .buffer = result,
      .buffer_size = result->width0,
   };
   const struct pipe_grid_info grid = {
      .block = {1, 1, 1},
      .grid = {1, 1, 1},
   };

   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &ssbo, 0x1);
   pctx->bind_compute_state(pctx, cso);
   pctx->launch_grid(pctx, &grid);

   /* A second dispatch in the batch does not decompress again. */
   struct agx_batch *batch = agx_context(pctx)->batch;
   pctx->launch_grid(pctx, &grid);
   CHECK(batch && agx_context(pctx)->batch == batch);
   return batch;
}

enum bind {
   IMAGE_LOAD,
   IMAGE_LOAD_R32UI,
   IMAGE_STORE,
   TEXTURE_R32UI,
   RENDER_R32UI,
   BLIT_R32UI,
   NUM_BINDS,
};

static const char *const bind_names[NUM_BINDS] = {
   [IMAGE_LOAD] = "image-load",
   [IMAGE_LOAD_R32UI] = "image-load-r32ui",
   [IMAGE_STORE] = "image-store",
   [TEXTURE_R32UI] = "texture-r32ui",
   [RENDER_R32UI] = "render-r32ui",
   [BLIT_R32UI] = "blit-r32ui",
};

static void
check_bind(struct pipe_context *pctx, struct pipe_resource *prsc,
           enum bind bind)
{
   struct pipe_screen *screen = pctx->screen;
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(screen);
   const bool agx2 = agx_gallium_descriptor_generation_is_agx2(
      agx_chip_descriptor_generation(dev->chip));

   CHECK(prsc);
   struct agx_resource *rsrc = agx_resource(prsc);
   struct agx_bo *bo = rsrc->bo;
   const uint64_t base = agx_map_gpu(rsrc);
   CHECK(agx_resource_is_shared(rsrc) && rsrc->layout.compressed);
   CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED);

   struct pipe_resource *result =
      pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                         256);
   CHECK(result);

   struct agx_batch *batch = NULL;
   void *cso = NULL;

   switch (bind) {
   case IMAGE_LOAD:
   case IMAGE_LOAD_R32UI:
   case IMAGE_STORE: {
      const bool store = bind == IMAGE_STORE;
      const unsigned access =
         store ? PIPE_IMAGE_ACCESS_WRITE : PIPE_IMAGE_ACCESS_READ;
      const struct pipe_image_view view = {
         .resource = prsc,
         .format = bind == IMAGE_LOAD_R32UI ? PIPE_FORMAT_R32_UINT
                                            : PIPE_FORMAT_R8G8B8A8_UNORM,
         .access = access,
         .shader_access = access,
      };

      pctx->set_shader_images(pctx, MESA_SHADER_COMPUTE, 0, 1, 0, &view);
      CHECK(rsrc->bo == bo);
      cso = create_image_cs(pctx, view.format, store);
      batch = dispatch(pctx, cso, result);

      if (agx2) {
         check_texture(compute_descriptor(batch, 1), rsrc, bind == IMAGE_LOAD);
         if (bind != IMAGE_LOAD)
            check_uncompressed_pbe(compute_descriptor(batch, 0), rsrc);
      }
      break;
   }

   case TEXTURE_R32UI: {
      struct pipe_sampler_view templ;
      u_sampler_view_default_template(&templ, prsc, PIPE_FORMAT_R32_UINT);
      struct pipe_sampler_view *view =
         pctx->create_sampler_view(pctx, prsc, &templ);
      CHECK(view);

      pctx->set_sampler_views(pctx, MESA_SHADER_COMPUTE, 0, 1, 0, &view);
      cso = create_fetch_cs(pctx);
      batch = dispatch(pctx, cso, result);
      if (agx2)
         check_texture(compute_descriptor(batch, 0), rsrc, false);

      pctx->set_sampler_views(pctx, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);
      pctx->sampler_view_release(pctx, view);
      break;
   }

   case RENDER_R32UI: {
      const struct pipe_framebuffer_state fb = {
         .width = SIZE,
         .height = SIZE,
         .layers = 1,
         .samples = 1,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = prsc, .format = PIPE_FORMAT_R32_UINT},
      };
      const union pipe_color_union color = {.ui = {1}};

      pctx->set_framebuffer_state(pctx, &fb);
      pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &color, 0, 0);
      batch = ctx->batch;
      CHECK(batch && (batch->feedback & PIPE_CLEAR_COLOR0));

      if (agx2) {
         const struct asahi_bg_eot eot = agx_build_bg_eot(batch, true, false);
         const void *usc =
            pool_lookup(&batch->pipeline_pool, eot.usc, AGX_USC_TEXTURE_LENGTH);
         CHECK(usc);
         agx_unpack(NULL, usc, USC_TEXTURE, words);
         check_uncompressed_pbe(
            pool_lookup(&batch->pool, words.buffer, AGX_PBE_LENGTH), rsrc);
      }
      break;
   }

   case BLIT_R32UI: {
      struct pipe_resource templ = *prsc;
      templ.format = PIPE_FORMAT_R32_UINT;
      templ.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
      templ.next = NULL;
      struct pipe_resource *src = screen->resource_create(screen, &templ);
      CHECK(src);

      struct pipe_blit_info info = {
         .src = {.resource = src, .format = PIPE_FORMAT_R32_UINT},
         .dst = {.resource = prsc, .format = PIPE_FORMAT_R32_UINT},
         .mask = util_format_get_mask(PIPE_FORMAT_R32_UINT),
         .filter = PIPE_TEX_FILTER_NEAREST,
      };
      u_box_2d(0, 0, SIZE, SIZE, &info.src.box);
      info.dst.box = info.src.box;
      pctx->blit(pctx, &info);
      batch = agx_writer_get(ctx, bo->handle);
      CHECK(batch);

      if (agx2)
         check_uncompressed_pbe(compute_descriptor(batch, 0), rsrc);
      pipe_resource_reference(&src, NULL);
      break;
   }

   default:
      CHECK(!"unknown bind");
   }

   /* A compatible read uses the compressed image. Everything else decompresses
    * it once, which writes it. */
   const bool compatible_read = bind == IMAGE_LOAD;
   CHECK(!batch->native_rejected);
   CHECK(count_decompress(batch, rsrc, agx2) == !compatible_read);
   CHECK(agx_writer_get(ctx, bo->handle) == (compatible_read ? NULL : batch));

   const unsigned submits_before = submits;
   const struct pipe_framebuffer_state no_fb = {0};
   pctx->set_shader_images(pctx, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);
   pctx->set_framebuffer_state(pctx, &no_fb);
   pctx->flush(pctx, NULL, 0);
   CHECK(submits > submits_before);

   /* Other processes still see this image, through the same modifier. */
   CHECK(rsrc->bo == bo && agx_map_gpu(rsrc) == base);
   CHECK(rsrc->layout.compressed && rsrc->layout.tiling == AIL_TILING_GPU);
   CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED);

   if (cso) {
      pctx->bind_compute_state(pctx, NULL);
      pctx->delete_compute_state(pctx, cso);
   }
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0);
   pipe_resource_reference(&result, NULL);
}

int
main(int argc, char **argv)
{
   enum bind bind = 0;
   while (argc == 2 && bind < NUM_BINDS && strcmp(argv[1], bind_names[bind]))
      bind++;
   if (argc != 2 || bind == NUM_BINDS) {
      fprintf(stderr, "usage: %s <bind>\n", argv[0]);
      return 2;
   }
   test_case = argv[1];

   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription asahi_driconf[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache option_info, option_cache;
   driParseOptionInfo(&option_info, asahi_driconf, ARRAY_SIZE(asahi_driconf));
   const struct pipe_screen_config config = {
      .options = &option_cache,
      .options_info = &option_info,
   };

   glsl_type_singleton_init_or_ref();
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   struct pipe_resource *allocated = create_shared(screen);
   check_bind(pctx, allocated, bind);

   struct pipe_resource *imported = import_shared(screen, allocated);
   check_bind(pctx, imported, bind);

   pipe_resource_reference(&imported, NULL);
   pipe_resource_reference(&allocated, NULL);
   printf("PASS %s on %s\n", test_case, agx_chip_name(agx_device(screen)->chip));

   pctx->destroy(pctx);
   screen->destroy(screen);
   glsl_type_singleton_decref();
   close(fd);
   return 0;
}
