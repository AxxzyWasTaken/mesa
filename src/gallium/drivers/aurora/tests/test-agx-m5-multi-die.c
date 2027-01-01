/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* What Gallium records on an M5 part of one die (g17s) and of two (g17d):
 *
 * - The screen opens on both, and only the two-die part selects memory-scoped
 *   compute ordering and coherent device memory in the compiler.
 * - Every compute launch, of an API shader or a precompiled one, ends in the
 *   memory-scoped flush, which two dies need between dependent dispatches.
 * - A layered image store into any mip level bounds every layer of the view.
 *   Parts without a layer operand describe it as 3D, whose depth is that of
 *   level zero, so the described depth has to grow with the level.
 * - Aligned buffer clears dispatch libagx_fill{_uint4} on the GPU when
 *   launchable (each ending in the memory-scoped flush); unaligned clears and
 *   query buffer results take the CPU path. */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"
#include "libagx_shaders.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define CDM_FLUSH_MEMORY_SCOPE 0x6000157cu

#define PBE_DIMENSION_2D_ARRAY 3
#define PBE_DIMENSION_3D       5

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
end_cs(struct pipe_context *pctx, nir_builder *b)
{
   const struct pipe_compute_state state = {
      .ir_type = PIPE_SHADER_IR_NIR,
      .prog = b->shader,
   };
   void *cso = pctx->create_compute_state(pctx, &state);
   CHECK(cso);
   return cso;
}

static void *
create_ssbo_cs(struct pipe_context *pctx)
{
   nir_builder b = begin_cs("ssbo store");
   nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   b.shader->info.num_ssbos = 1;
   nir_store_ssbo(&b, id, nir_imm_int(&b, 0), nir_ishl_imm(&b, id, 2),
                  .write_mask = 0x1, .align_mul = 4);
   return end_cs(pctx, &b);
}

static void *
create_image_cs(struct pipe_context *pctx, enum glsl_sampler_dim dim)
{
   nir_builder b = begin_cs("layered image store");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *id = nir_load_global_invocation_id(&b, 32);

   b.shader->info.num_images = 1;
   BITSET_SET(b.shader->info.images_used, 0);
   nir_image_store(&b, zero, nir_pad_vector_imm_int(&b, id, 0, 4), zero,
                   nir_imm_vec4(&b, 1, 0, 0, 1), zero, .image_dim = dim,
                   .image_array = dim == GLSL_SAMPLER_DIM_2D,
                   .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                   .access = ACCESS_NON_READABLE,
                   .src_type = nir_type_float32);
   return end_cs(pctx, &b);
}

/* Every launch recorded in the open batch ends in the memory-scoped flush, the
 * last of a command ahead of the stream terminator. Returns the number of
 * launches. */
static unsigned
check_launch_tails(struct agx_context *ctx)
{
   struct agx_batch *batch = ctx->batch;
   CHECK(batch && !batch->native_rejected && batch->cdm.bo);
   const uint8_t *cdm = agx_bo_map(batch->cdm.bo);
   unsigned count = 0;

   const struct agx_cdm_dispatch *stop =
      util_dynarray_end(&batch->cdm_dispatch);
   util_dynarray_foreach(&batch->cdm_dispatch, struct agx_cdm_dispatch, d) {
      uint32_t tail;
      const bool last = d + 1 == stop || !d[1].joined;
      const uint32_t after =
         sizeof(tail) + (last ? AGX3_CDM_STREAM_TERMINATE_SIZE : 0);
      CHECK(d->end >= d->start + after);
      memcpy(&tail, cdm + d->end - after, sizeof(tail));
      if (tail != CDM_FLUSH_MEMORY_SCOPE) {
         fprintf(stderr, "launch %u ends in 0x%08x\n", count, tail);
         exit(1);
      }
      ++count;
   }
   return count;
}

static void
check_compute(struct pipe_screen *screen, struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_resource *buf =
      pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                         4096);
   CHECK(buf);

   const struct pipe_shader_buffer sb = {.buffer = buf, .buffer_size = 4096};
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 1);

   void *cso = create_ssbo_cs(pctx);
   const struct pipe_grid_info grid = {
      .block = {1, 1, 1},
      .grid = {1024, 1, 1},
   };

   /* Two API dispatches in one batch, then one after the application's
    * barrier, which may submit the first two. */
   pctx->bind_compute_state(pctx, cso);
   pctx->launch_grid(pctx, &grid);
   pctx->launch_grid(pctx, &grid);
   CHECK(check_launch_tails(ctx) == 2);
   pctx->memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
   pctx->launch_grid(pctx, &grid);
   CHECK(check_launch_tails(ctx) >= 1);
   pctx->flush(pctx, NULL, 0);

   /* A precompiled dispatch: the kernel that counts a draw's vertices. */
   struct agx_batch *batch = agx_get_compute_batch(ctx);
   CHECK(batch);
   agx_batch_init_state(batch);
   agx_batch_writes_range(batch, agx_resource(buf), 0, 4096);
   const uint64_t va = agx_map_gpu(agx_resource(buf));
   libagx_increment_ia(batch, agx_1d(1), AGX_BARRIER_ALL, va, va + 4, va + 8,
                       va + 12, va + 16, va + 64, MESA_PRIM_TRIANGLES, 0);
   CHECK(check_launch_tails(ctx) == 1);
   pctx->flush(pctx, NULL, 0);

   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0);
   pctx->bind_compute_state(pctx, NULL);
   pctx->delete_compute_state(pctx, cso);
   pipe_resource_reference(&buf, NULL);
}

/* Buffer clears and query results written to a buffer reach the buffer, and
 * leave the dispatches already recorded alone. */
static void
check_buffer_writes(struct pipe_screen *screen, struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_resource *bufs[2];
   for (unsigned i = 0; i < ARRAY_SIZE(bufs); ++i) {
      bufs[i] = pipe_buffer_create(
         screen, PIPE_BIND_SHADER_BUFFER | PIPE_BIND_QUERY_BUFFER,
         PIPE_USAGE_DEFAULT, 4096);
      CHECK(bufs[i]);
   }

   const struct pipe_shader_buffer sb = {.buffer = bufs[0],
                                         .buffer_size = 4096};
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 1);
   void *cso = create_ssbo_cs(pctx);
   const struct pipe_grid_info grid = {
      .block = {1, 1, 1},
      .grid = {1024, 1, 1},
   };
   pctx->bind_compute_state(pctx, cso);
   pctx->launch_grid(pctx, &grid);

   /* Clears of 16-byte and of 4-byte alignment, and of every value size */
   static const struct {
      unsigned offset, size;
   } ranges[] = {{0, 4096}, {16, 64}, {4, 48}, {1024, 16}};
   uint32_t got[1024], want[1024];
   const uint8_t value[16] = {1, 2,  3,  4,  5,  6,  7,  8,
                              9, 10, 11, 12, 13, 14, 15, 16};
   const bool gpu_fill_uint4 = agx_precomp_launchable(ctx, LIBAGX_FILL_UINT4);
   const bool gpu_fill = agx_precomp_launchable(ctx, LIBAGX_FILL);

   /* CPU-fallback clears write directly and leave recorded GPU work alone. */
   memset(want, 0, sizeof(want));
   pipe_buffer_write(pctx, bufs[1], 0, sizeof(want), want);
   for (unsigned r = 0; r < ARRAY_SIZE(ranges); ++r) {
      for (unsigned value_B = 1; value_B <= 16; value_B *= 2) {
         const unsigned offset = ranges[r].offset, size = ranges[r].size;
         const bool aligned_16 =
            util_is_aligned(offset, 16) && util_is_aligned(size, 16);
         const bool aligned_4 =
            util_is_aligned(offset, 4) && util_is_aligned(size, 4);
         const bool gpu_clear =
            (aligned_16 && gpu_fill_uint4) ||
            (aligned_4 && value_B <= 4 && gpu_fill);
         if (gpu_clear)
            continue;
         pctx->clear_buffer(pctx, bufs[1], offset, size, value, value_B);
         for (unsigned i = 0; i < size; ++i)
            ((uint8_t *)want)[offset + i] = value[i % value_B];
         pipe_buffer_read(pctx, bufs[1], 0, sizeof(got), got);
         CHECK(!memcmp(got, want, sizeof(got)));
      }
   }
   CHECK(check_launch_tails(ctx) == 1);

   /* GPU-dispatched clears append to the compute batch with memory-scoped
    * flush tails. */
   unsigned expected_launches = 1;
   for (unsigned r = 0; r < ARRAY_SIZE(ranges); ++r) {
      for (unsigned value_B = 1; value_B <= 16; value_B *= 2) {
         const unsigned offset = ranges[r].offset, size = ranges[r].size;
         const bool aligned_16 =
            util_is_aligned(offset, 16) && util_is_aligned(size, 16);
         const bool aligned_4 =
            util_is_aligned(offset, 4) && util_is_aligned(size, 4);
         const bool gpu_clear =
            (aligned_16 && gpu_fill_uint4) ||
            (aligned_4 && value_B <= 4 && gpu_fill);
         if (!gpu_clear)
            continue;
         pctx->clear_buffer(pctx, bufs[1], offset, size, value, value_B);
         expected_launches++;
         CHECK(check_launch_tails(ctx) == expected_launches);
      }
   }

   /* A query that counted nothing has the result zero. */
   struct pipe_query *query =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(query && pctx->begin_query(pctx, query));
   CHECK(pctx->end_query(pctx, query));
   const uint64_t marker = UINT64_MAX;
   uint64_t result = UINT64_MAX;
   pipe_buffer_write(pctx, bufs[1], 0, sizeof(marker), &marker);
   pctx->get_query_result_resource(pctx, query, PIPE_QUERY_WAIT,
                                   PIPE_QUERY_TYPE_U64, 0, bufs[1], 0);
   pipe_buffer_read(pctx, bufs[1], 0, sizeof(result), &result);
   CHECK(result == 0);
   pctx->destroy_query(pctx, query);

   pctx->flush(pctx, NULL, 0);
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0);
   pctx->bind_compute_state(pctx, NULL);
   pctx->delete_compute_state(pctx, cso);
   for (unsigned i = 0; i < ARRAY_SIZE(bufs); ++i)
      pipe_resource_reference(&bufs[i], NULL);
}

static const uint8_t *
pool_lookup(struct agx_pool *pool, uint64_t addr, size_t len)
{
   util_dynarray_foreach(&pool->bos, struct agx_bo *, it) {
      struct agx_bo *bo = *it;
      if (addr >= bo->va->addr && addr + len <= bo->va->addr + bo->size)
         return (const uint8_t *)agx_bo_map(bo) + (addr - bo->va->addr);
   }
   return NULL;
}

/* Store through a layered view of @level and read the dimension and the
 * number of layers or slices that its write descriptor has. */
static void
check_store(struct pipe_screen *screen, struct pipe_context *pctx,
            enum pipe_texture_target target, unsigned layers, unsigned level,
            unsigned dimension, unsigned described)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(screen);
   const bool is_3d = target == PIPE_TEXTURE_3D;
   const struct pipe_resource templ = {
      .target = target,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 256,
      .height0 = 256,
      .depth0 = is_3d ? layers : 1,
      .array_size = is_3d ? 1 : layers,
      .last_level = 3,
      .bind = PIPE_BIND_SHADER_IMAGE | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *tex = screen->resource_create(screen, &templ);
   CHECK(tex);

   /* As st_convert_image() makes it */
   const unsigned view_layers = is_3d ? u_minify(layers, level) : layers;
   const struct pipe_image_view view = {
      .resource = tex,
      .format = templ.format,
      .access = PIPE_IMAGE_ACCESS_WRITE,
      .shader_access = PIPE_IMAGE_ACCESS_WRITE,
      .u.tex = {.level = level, .last_layer = view_layers - 1},
   };
   pctx->set_shader_images(pctx, MESA_SHADER_COMPUTE, 0, 1, 0, &view);

   void *cso = create_image_cs(
      pctx, is_3d ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D);
   const struct pipe_grid_info grid = {
      .block = {1, 1, 1},
      .grid = {u_minify(256, level), u_minify(256, level), view_layers},
   };
   pctx->bind_compute_state(pctx, cso);
   pctx->launch_grid(pctx, &grid);
   CHECK(check_launch_tails(ctx) >= 1);

   /* The only image's records are the last of the table: texture, PBE, ... */
   struct agx_batch *batch = ctx->batch;
   const struct agx_uncompiled_shader *so = cso;
   const unsigned size =
      agx_gallium_pbe_descriptor_size(agx_chip_descriptor_generation(dev->chip));
   const unsigned count = batch->texture_count[MESA_SHADER_COMPUTE];
   const unsigned records = so->info.image_records;
   CHECK(records >= 2 && count >= records);
   const uint8_t *pbe = pool_lookup(
      &batch->pool,
      batch->stage_uniforms[MESA_SHADER_COMPUTE].texture_base +
         (uint64_t)(count - records + 1) * size,
      size);
   CHECK(pbe);

   uint64_t words[2];
   memcpy(words, pbe, sizeof(words));
   const unsigned got_dimension = words[0] & 0xf;
   const unsigned got_layers = ((words[1] >> 44) & 0xffff) + 1;
   if (got_dimension != dimension || got_layers != described) {
      fprintf(stderr,
              "target %u, %u layers, level %u: dimension %u of %u layers, "
              "expected %u of %u\n",
              target, layers, level, got_dimension, got_layers, dimension,
              described);
      exit(1);
   }

   pctx->flush(pctx, NULL, 0);
   pctx->set_shader_images(pctx, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);
   pctx->bind_compute_state(pctx, NULL);
   pctx->delete_compute_state(pctx, cso);
   pipe_resource_reference(&tex, NULL);
}

static void
check_layered_stores(struct pipe_screen *screen, struct pipe_context *pctx)
{
   const struct agx_device *dev = agx_device(screen);
   const bool layer_operand = agx_chip_m5_layer_operand(dev->chip);
   const unsigned dimension =
      layer_operand ? PBE_DIMENSION_2D_ARRAY : PBE_DIMENSION_3D;

   for (unsigned level = 0; level < 4; ++level) {
      const unsigned scale = layer_operand ? 0 : level;

      check_store(screen, pctx, PIPE_TEXTURE_2D_ARRAY, 6, level, dimension,
                  6 << scale);
      check_store(screen, pctx, PIPE_TEXTURE_CUBE, 6, level, dimension,
                  6 << scale);

      /* The slices of the level, whatever the part does for arrays */
      check_store(screen, pctx, PIPE_TEXTURE_3D, 21, level, PBE_DIMENSION_3D,
                  u_minify(21, level) << level);
   }
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct agx_device *dev = agx_device(screen);
   const char *profile = getenv("ASAHI_SHIM_CHIP");
   CHECK(profile && agx_chip_g17_m5(dev->chip));
   const bool multi_die = !strncmp(profile, "g17d", 4);
   CHECK((dev->params.num_dies > 1) == multi_die);
   CHECK(!!(agx_chip_info(dev->chip)->quirks & AGX_QUIRK_MULTI_DIE) ==
         multi_die);
   CHECK(agx_cdm_ordering_memory_scope(dev) == multi_die);
   CHECK((agx_gather_device_key(dev).needs_g13x_coherency == U_TRISTATE_YES) ==
         multi_die);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   check_compute(screen, pctx);
   check_buffer_writes(screen, pctx);
   check_layered_stores(screen, pctx);

   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);

   printf("PASS %s multi-die\n", profile);
   return 0;
}
