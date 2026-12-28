/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The scissor of a draw in a viewport that has an edge between two pixels (run
 * under the no-op DRM shim, one run per chip).
 *
 * The hardware does not cut primitives at the viewport, only the scissor does.
 * It must not show a pixel that has no sample in the viewport to filled
 * triangles, or those that go past the viewport fill it. Without GL_MULTISAMPLE,
 * only the center of the pixel counts. Lines need all pixels that the viewport
 * touches.
 *
 * If the viewport ends between the samples of a pixel, the scissor has to show
 * it. The fragment prolog or epilog then has to kill the samples outside.
 */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/lib/agx3c_va.h"
#include "aurora/lib/agx_ppp_hal300_depth_bias_scissor_core.h"
#include "aurora/lib/agx_vdm_ppp_state_core.h"
#include "aurora/lib/agx_vdm_state_update_core.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_simple_shaders.h"
#include "util/xmlconfig.h"
#include "agx_bo.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define SIZE 128

struct rect {
   unsigned minx, miny, maxx, maxy;
};

static struct pipe_context *pctx;
static enum agx_chip chip;
static bool failed;

static const void *
batch_data(struct agx_batch *batch, uint64_t address, size_t size)
{
   util_dynarray_foreach(&batch->pool.bos, struct agx_bo *, bo) {
      const uint64_t base = (*bo)->va->addr;
      if (address >= base && address - base <= (*bo)->size &&
          size <= (*bo)->size - (address - base))
         return (const uint8_t *)agx_bo_map(*bo) + (address - base);
   }
   CHECK(!"the batch owns its state");
   return NULL;
}

/* The scissor in the state that a draw has put in the stream of an M5 or M6,
 * from @start on. */
static bool
hal300_scissor(struct agx_batch *batch, const uint8_t *start, struct rect *rect)
{
   const uint8_t *end = batch->vdm.current, *cur = start;
   bool found = false;

   for (; cur + AGX_VDM_STATE_UPDATE_LENGTH <= end; cur += 4) {
      uint32_t word;
      memcpy(&word, cur, sizeof(word));
      if (word == AGX_VDM_STATE_UPDATE_HEADER)
         break;
   }
   for (cur += AGX_VDM_STATE_UPDATE_LENGTH;
        cur + AGX_VDM_PPP_STATE_CORE_LENGTH <= end;
        cur += AGX_VDM_PPP_STATE_CORE_LENGTH) {
      uint64_t address;
      uint32_t words;
      if (!agx_vdm_ppp_state_core_unpack(
             chip, cur, AGX_VDM_PPP_STATE_CORE_LENGTH, &address, &words))
         break;

      struct agx_ppp_hal300_depth_bias_scissor_bases_fields bases;
      if (!agx_ppp_hal300_depth_bias_scissor_bases_unpack(
             chip, batch_data(batch, AGX_M5_DRIVER_BASE + address, words * 4),
             words * 4, &bases))
         continue;

      struct agx_ppp_hal300_scissor_record_fields scissor;
      CHECK(agx_ppp_hal300_scissor_record_unpack(
         chip,
         batch_data(batch, bases.scissor_base,
                    AGX_PPP_HAL300_SCISSOR_RECORD_LENGTH),
         AGX_PPP_HAL300_SCISSOR_RECORD_LENGTH, &scissor));
      *rect = (struct rect){scissor.min_x, scissor.min_y, scissor.max_x,
                            scissor.max_y};
      found = true;
   }
   return found;
}

/* Draws and returns whether that emitted a scissor, and which. */
static bool
draw(enum mesa_prim mode, struct rect *rect)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);
   const unsigned draws = batch->draws, refused = batch->draws_refused;
   const size_t scissors = batch->scissor.size;
   const uint8_t *start = batch->vdm.current;

   const struct pipe_draw_info info = {.mode = mode, .instance_count = 1};
   const struct pipe_draw_start_count_bias range = {.count = 6};
   pctx->draw_vbo(pctx, &info, 0, NULL, &range, 1);
   CHECK(ctx->batch == batch && batch->draws == draws + 1 &&
         batch->draws_refused == refused);

   if (agx_chip_hal300_path(chip))
      return hal300_scissor(batch, start, rect);
   if (batch->scissor.size == scissors)
      return false;

   agx_unpack(stderr,
              (const uint8_t *)batch->scissor.data + batch->scissor.size -
                 AGX_SCISSOR_LENGTH,
              SCISSOR, cfg);
   *rect = (struct rect){cfg.min_x, cfg.min_y, cfg.max_x, cfg.max_y};
   return true;
}

/* In 1/256 pixel, as the hardware rounds. */
static int
fixed(float v)
{
   return (int)floorf(v * 256.0f + 0.5f);
}

/* The first and last pixel that the viewport from @a to @b shows. */
static void
expected_range(float a, float b, const uint8_t *samples, unsigned count,
               unsigned *min, unsigned *max)
{
   const int from = MIN2(fixed(a), fixed(b)), to = MAX2(fixed(a), fixed(b));
   *min = *max = SIZE;
   for (int p = SIZE - 1; p >= 0; --p) {
      bool shown = !count && p * 256 < to && (p + 1) * 256 > from;
      for (unsigned i = 0; i < count; ++i) {
         const int at = p * 256 + samples[i] * 16;
         shown |= at >= from && at < to;
      }
      if (shown) {
         *max = *min == SIZE ? p + 1 : *max;
         *min = p;
      }
   }
}

/* The samples of the pixels at @p that are in the viewport from @a to @b. */
static unsigned
samples_inside(float a, float b, const uint8_t *samples, unsigned count,
               unsigned p)
{
   const int from = MIN2(fixed(a), fixed(b)), to = MAX2(fixed(a), fixed(b));
   unsigned mask = 0;
   for (unsigned i = 0; i < count; ++i) {
      const int at = p * 256 + samples[i] * 16;
      mask |= at >= from && at < to ? 1u << i : 0;
   }
   return mask;
}

/* What the fragment program of the last draw was linked from. */
static const struct agx_fast_link_key *
linked_key(const struct agx_context *ctx)
{
   hash_table_foreach(ctx->stage[MESA_SHADER_FRAGMENT].shader->linked_shaders,
                      entry) {
      if (entry->data == ctx->linked.fs)
         return entry->key;
   }
   CHECK(!"the fragment shader owns the linked program");
   return NULL;
}

/* Whether the fragment program of the last draw kills the samples outside of
 * the viewport from @edges[0] to @edges[1], in x and in y. If @want, it has to
 * if there are any. It gets the right ones. */
static bool
check_cut(const float edges[2][2], const uint8_t *const samples[2],
          unsigned count, bool want, const char *name)
{
   const struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = ctx->batch;
   const struct agx_fast_link_key *key = linked_key(ctx);
   const struct agx_fs_prolog_key *prolog = &key->prolog.fs;
   const struct agx_fs_epilog_key *epilog = &key->epilog.fs;
   const unsigned all = BITFIELD_MASK(count);
   unsigned shown[2][2];
   bool partial = false;

   for (unsigned c = 0; c < 2; ++c) {
      expected_range(edges[0][c], edges[1][c], samples[c], count, &shown[c][0],
                     &shown[c][1]);
      for (unsigned p = shown[c][0]; p < shown[c][1]; ++p)
         partial |= samples_inside(edges[0][c], edges[1][c], samples[c], count,
                                   p) != all;
   }
   want &= partial;

   const bool in_epilog = agx_chip_native_agx3(chip);
   if (prolog->viewport_cuts != (want && !in_epilog) ||
       epilog->viewport_cuts != (want && in_epilog)) {
      printf("FAIL %ux, %s: cut in the prolog %u, epilog %u; expected %s\n",
             count, name, prolog->viewport_cuts, epilog->viewport_cuts,
             !want       ? "no cut"
             : in_epilog ? "one in the epilog"
                         : "one in the prolog");
      failed = true;
      return want;
   }
   if (!want)
      return false;

   /* The program gets the address of the root, and that has the record. */
   const unsigned root_B = offsetof(struct agx_draw_uniforms, viewport_cut);
   CHECK(prolog->viewport_cut_root_B + epilog->viewport_cut_root_B == root_B);
   uint64_t address;
   memcpy(&address,
          batch_data(batch,
                     batch->uniforms.tables[AGX_SYSVAL_TABLE_ROOT] + root_B,
                     sizeof(address)),
          sizeof(address));
   const struct agx_viewport_cut *cut =
      batch_data(batch, address, sizeof(*cut));

   for (unsigned c = 0; c < 2; ++c) {
      for (unsigned p = shown[c][0]; p < shown[c][1]; ++p) {
         const unsigned inside =
            samples_inside(edges[0][c], edges[1][c], samples[c], count, p);
         unsigned hidden = 0;
         for (unsigned e = c; e < 4; e += 2)
            hidden |= cut->edge[e].pixel == p ? cut->edge[e].hidden : 0;
         if ((all & ~hidden) != inside) {
            printf("FAIL %ux, %s: %s %u keeps the samples %#x, expected %#x\n",
                   count, name, c ? "row" : "column", p, all & ~hidden, inside);
            failed = true;
         }
      }
   }
   return true;
}

static const struct {
   const char *name;
   float x0, y0, x1, y1;
} viewports[] = {
   {"10.7 to 100.2", 10.7f, 10.7f, 100.2f, 100.2f},
   {"10.3 to 100.5", 10.3f, 10.3f, 100.5f, 100.5f},
   {"10.9 to 100.1", 10.9f, 10.9f, 100.1f, 100.1f},
   {"flipped", 10.7f, 100.2f, 100.6f, 10.3f},
   {"past the target", -5.3f, 20.6f, 300.7f, 127.4f},
};

/* The rasterizers to switch between. */
enum mode { FILL, LINES, FILL_SCISSOR, WIREFRAME, FILL_PIXELS, NUM_MODES };

int
main(void)
{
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
   chip = agx_device(screen)->chip;
   pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   static const float vertices[6][8];
   struct pipe_resource *buffer = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(vertices));
   CHECK(buffer);
   pipe_buffer_write(pctx, buffer, 0, sizeof(vertices), vertices);
   const struct pipe_vertex_buffer vertex_buffer = {.buffer.resource = buffer};
   pctx->set_vertex_buffers(pctx, 1, &vertex_buffer);
   const enum pipe_format vec4 = PIPE_FORMAT_R32G32B32A32_FLOAT;
   const struct pipe_vertex_element elements[2] = {
      {.src_format = vec4, .src_stride = 32},
      {.src_offset = 16, .src_format = vec4, .src_stride = 32},
   };
   void *ve = pctx->create_vertex_elements_state(pctx, 2, elements);
   const enum tgsi_semantic semantics[] = {TGSI_SEMANTIC_POSITION,
                                           TGSI_SEMANTIC_GENERIC};
   const unsigned indices[] = {0, 0};
   void *vs =
      util_make_vertex_passthrough_shader(pctx, 2, semantics, indices, false);
   void *fs = util_make_fragment_passthrough_shader(
      pctx, TGSI_SEMANTIC_GENERIC, TGSI_INTERPOLATE_PERSPECTIVE, false);
   const struct pipe_blend_state blend = {
      .rt[0].colormask = PIPE_MASK_RGBA,
   };
   void *bs = pctx->create_blend_state(pctx, &blend);
   const struct pipe_blend_state masked = {0};
   const struct pipe_blend_state additive = {
      .rt[0] =
         {
            .blend_enable = true,
            .rgb_func = PIPE_BLEND_ADD,
            .rgb_src_factor = PIPE_BLENDFACTOR_ONE,
            .rgb_dst_factor = PIPE_BLENDFACTOR_ONE,
            .alpha_func = PIPE_BLEND_ADD,
            .alpha_src_factor = PIPE_BLENDFACTOR_ONE,
            .alpha_dst_factor = PIPE_BLENDFACTOR_ONE,
            .colormask = PIPE_MASK_RGBA,
         },
   };
   void *bs_masked = pctx->create_blend_state(pctx, &masked);
   void *bs_additive = pctx->create_blend_state(pctx, &additive);
   CHECK(bs_masked && bs_additive);
   const struct pipe_depth_stencil_alpha_state zsa = {0};
   void *zs = pctx->create_depth_stencil_alpha_state(pctx, &zsa);
   CHECK(ve && vs && fs && bs && zs);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);
   pctx->bind_blend_state(pctx, bs);
   pctx->bind_depth_stencil_alpha_state(pctx, zs);
   pctx->set_sample_mask(pctx, 0xf);
   const struct pipe_scissor_state scissor = {20, 4, 90, 50};
   pctx->set_scissor_states(pctx, 0, 1, &scissor);

   void *rasterizers[NUM_MODES];
   for (enum mode i = 0; i < NUM_MODES; ++i) {
      const unsigned fill =
         i == WIREFRAME ? PIPE_POLYGON_MODE_LINE : PIPE_POLYGON_MODE_FILL;
      const struct pipe_rasterizer_state rast = {
         .fill_front = fill,
         .fill_back = fill,
         .front_ccw = true,
         .depth_clip_near = true,
         .depth_clip_far = true,
         .clip_halfz = true,
         .line_width = 1.0f,
         .multisample = i != FILL_PIXELS,
         .scissor = i == FILL_SCISSOR,
      };
      rasterizers[i] = pctx->create_rasterizer_state(pctx, &rast);
      CHECK(rasterizers[i]);
   }

   /* agx_default_sample_positions() */
   static const struct {
      unsigned count;
      uint8_t x[4], y[4];
   } samples[] = {
      {1, {8}, {8}},
      {4, {6, 14, 2, 10}, {2, 6, 10, 14}},
   };
   struct pipe_resource *targets[ARRAY_SIZE(samples)];
   unsigned cuts = 0;

   printf("%s\n", agx_chip_name(chip));
   for (unsigned s = 0; s < ARRAY_SIZE(samples); ++s) {
      const unsigned count = samples[s].count;
      const struct pipe_resource template = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = SIZE,
         .height0 = SIZE,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = count > 1 ? count : 0,
         .nr_storage_samples = count > 1 ? count : 0,
         .bind = PIPE_BIND_RENDER_TARGET,
      };
      targets[s] = screen->resource_create(screen, &template);
      CHECK(targets[s]);
      const struct pipe_framebuffer_state fb = {
         .width = SIZE,
         .height = SIZE,
         .samples = count,
         .layers = 1,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = targets[s], .format = template.format},
      };
      pctx->set_framebuffer_state(pctx, &fb);

      for (unsigned v = 0; v < ARRAY_SIZE(viewports); ++v) {
         const float x0 = viewports[v].x0, x1 = viewports[v].x1;
         const float y0 = viewports[v].y0, y1 = viewports[v].y1;
         const struct pipe_viewport_state vp = {
            .scale = {(x1 - x0) / 2, (y1 - y0) / 2, 1.0f},
            .translate = {(x0 + x1) / 2, (y0 + y1) / 2, 0.0f},
         };
         pctx->set_viewport_states(pctx, 0, 1, &vp);

         /* Everything but the first draw keeps the viewport of the one before,
          * and changes only the primitive or the rasterizer. */
         static const enum mode modes[] = {
            FILL,  LINES, FILL,        WIREFRAME, FILL, FILL_SCISSOR,
            LINES, FILL,  FILL_PIXELS, FILL,      FILL_PIXELS,
         };
         struct rect got = {0};
         const float edges[2][2] = {{x0, y0}, {x1, y1}};
         const uint8_t *const positions[2] = {samples[s].x, samples[s].y};
         for (unsigned i = 0; i < ARRAY_SIZE(modes); ++i) {
            const enum mode mode = modes[i];
            pctx->bind_rasterizer_state(pctx, rasterizers[mode]);
            draw(mode == LINES ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES, &got);

            /* The first entry has the center of the pixel. */
            const unsigned e = mode == FILL_PIXELS ? 0 : s;
            const unsigned n =
               mode == LINES || mode == WIREFRAME ? 0 : samples[e].count;
            struct rect want;
            expected_range(x0, x1, samples[e].x, n, &want.minx, &want.maxx);
            expected_range(y0, y1, samples[e].y, n, &want.miny, &want.maxy);
            if (mode == FILL_SCISSOR) {
               want.minx = MAX2(want.minx, scissor.minx);
               want.miny = MAX2(want.miny, scissor.miny);
               want.maxx = MIN2(want.maxx, scissor.maxx);
               want.maxy = MIN2(want.maxy, scissor.maxy);
            }

            const bool ok = !memcmp(&got, &want, sizeof(got));
            static const char *names[] = {"fill", "lines", "scissor",
                                          "wireframe", "whole pixels"};
            if (!ok) {
               printf("FAIL %ux, %s, draw %u, %s: [%u, %u) x [%u, %u), "
                      "expected [%u, %u) x [%u, %u)\n",
                      count, viewports[v].name, i, names[mode], got.minx,
                      got.maxx, got.miny, got.maxy, want.minx, want.maxx,
                      want.miny, want.maxy);
            }
            failed |= !ok;

            /* Without GL_MULTISAMPLE all samples are like the center. */
            cuts += check_cut(edges, positions, count,
                              mode == FILL || mode == FILL_SCISSOR,
                              viewports[v].name);
         }

         /* The same viewport with other fragment programs. The M6 cannot keep
          * a target and kill samples at once. It has to draw all of them, not
          * refuse the draw. */
         pctx->bind_rasterizer_state(pctx, rasterizers[FILL]);
         pctx->bind_blend_state(pctx, bs_additive);
         draw(MESA_PRIM_TRIANGLES, &got);
         check_cut(edges, positions, count, true, "blended");
         pctx->bind_blend_state(pctx, bs_masked);
         draw(MESA_PRIM_TRIANGLES, &got);
         check_cut(edges, positions, count, !agx_chip_is_agx3d(chip), "masked");
         pctx->bind_blend_state(pctx, bs);
         draw(MESA_PRIM_TRIANGLES, &got);
         check_cut(edges, positions, count, true, "after both");
      }
      /* One sample is always in the center, where the scissor is enough. */
      CHECK((cuts > 0) == (count > 1));

      /* With whole edges the primitive makes no difference. M1 and M2 can keep
       * the scissor then, the others emit it with the rest of the state. */
      if (agx_chip_is_agx2(chip)) {
         const struct pipe_viewport_state vp = {
            .scale = {40, -30, 1},
            .translate = {50, 60, 0},
         };
         struct rect got = {0};
         pctx->set_viewport_states(pctx, 0, 1, &vp);
         pctx->bind_rasterizer_state(pctx, rasterizers[FILL]);
         CHECK(draw(MESA_PRIM_TRIANGLES, &got));
         CHECK(got.minx == 10 && got.maxx == 90);
         CHECK(got.miny == 30 && got.maxy == 90);
         CHECK(!draw(MESA_PRIM_LINES, &got));
         CHECK(!draw(MESA_PRIM_TRIANGLES, &got));
      }
   }

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->bind_blend_state(pctx, NULL);
   pctx->delete_blend_state(pctx, bs);
   pctx->delete_blend_state(pctx, bs_masked);
   pctx->delete_blend_state(pctx, bs_additive);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_depth_stencil_alpha_state(pctx, zs);
   pctx->bind_rasterizer_state(pctx, NULL);
   for (enum mode i = 0; i < NUM_MODES; ++i)
      pctx->delete_rasterizer_state(pctx, rasterizers[i]);
   for (unsigned s = 0; s < ARRAY_SIZE(samples); ++s)
      pipe_resource_reference(&targets[s], NULL);
   pipe_resource_reference(&buffer, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   if (!failed)
      puts("the scissors and the cuts match the viewports");
   return failed;
}
