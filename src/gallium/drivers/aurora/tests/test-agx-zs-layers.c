/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* The colours of a framebuffer may have more layers than its depth and stencil.
 * Under the no-op DRM shim, check that no render reaches past the last layer of
 * depth or stencil, that a clear still covers all layers of each attachment, and
 * that a render without depth and stencil keeps all layers of the colours. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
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

#define C0 PIPE_CLEAR_COLOR0
#define Z  PIPE_CLEAR_DEPTH
#define S  PIPE_CLEAR_STENCIL

static const struct {
   const char *name;
   unsigned size, color_layers, zs_layers;
   enum pipe_format zs_format;
   bool depth_test;
} cases[] = {
   {"a small depth layer", 32, 128, 1, PIPE_FORMAT_Z32_FLOAT, true},
   {"a large depth layer", 256, 6, 1, PIPE_FORMAT_Z32_FLOAT, true},
   {"two depth layers of six", 128, 6, 2, PIPE_FORMAT_Z32_FLOAT, true},
   {"depth and stencil", 128, 6, 1, PIPE_FORMAT_Z32_FLOAT_S8X24_UINT, true},
   {"depth that isn't used", 128, 6, 1, PIPE_FORMAT_Z32_FLOAT, false},
   {"as many depth layers", 128, 6, 6, PIPE_FORMAT_Z32_FLOAT, true},
};

static int (*real_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *);
static struct drm_asahi_cmd_render renders[512];
static unsigned num_renders;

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
      if (h.cmd_type != DRM_ASAHI_CMD_RENDER)
         continue;
      CHECK(num_renders < ARRAY_SIZE(renders));
      struct drm_asahi_cmd_render *r = &renders[num_renders++];
      memset(r, 0, sizeof(*r));
      memcpy(r, data + i + sizeof(h), MIN2(h.size, sizeof(*r)));
   }
   return real_submit(dev, submit, virt);
}

static void *
create_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "small-triangle");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, id, 1));
   nir_def *y = nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, id, 1), 1));
   nir_def *pos = nir_vec4(&b, nir_fmul_imm(&b, x, 0.25),
                           nir_fmul_imm(&b, y, 0.25), nir_imm_float(&b, 0.0),
                           nir_imm_float(&b, 1.0));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return pctx->create_vs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = b.shader});
}

static void *
create_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "color");
   nir_store_output(&b, nir_imm_vec4(&b, 0.25, 0.5, 0.75, 1.0),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = FRAG_RESULT_DATA0,
                       .num_slots = 1,
                    });
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return pctx->create_fs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = b.shader});
}

static struct pipe_surface
create_surface(struct pipe_screen *screen, enum pipe_format format,
               unsigned bind, unsigned size, unsigned layers)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D_ARRAY,
      .format = format,
      .width0 = size,
      .height0 = size,
      .depth0 = 1,
      .array_size = layers,
      .bind = PIPE_BIND_SAMPLER_VIEW | bind,
   };
   struct pipe_resource *image = screen->resource_create(screen, &templ);
   CHECK(image);
   agx_resource_set_valid(agx_resource(image), 0);
   if (agx_resource(image)->separate_stencil)
      agx_resource_set_valid(agx_resource(image)->separate_stencil, 0);
   return (struct pipe_surface){
      .texture = image,
      .format = format,
      .last_layer = layers - 1,
   };
}

/* Bits 31:14 of a stride count its units, minus one: pages if bit 0 is set, or
 * else lines. */
static bool
inside(uint64_t base, uint32_t stride, unsigned layers, bool lines,
       uint64_t start, uint64_t size)
{
   const uint64_t unit = lines || !(stride & 1) ? AIL_CACHELINE : AIL_PAGESIZE;
   const uint64_t last =
      base + (layers - 1) * (((uint64_t)(stride >> 14) + 1) * unit);
   return !base || (base >= start && last < start + size);
}

static bool
zls_inside(const struct drm_asahi_cmd_render *r, struct agx_resource *z)
{
   struct agx_resource *s = z->separate_stencil;
   const uint64_t zs = agx_map_gpu(z), ss = s ? agx_map_gpu(s) : 0;
   return inside(r->depth.base, r->depth.stride, r->layers, false, zs,
                 z->layout.size_B) &&
          inside(r->depth.comp_base, r->depth.comp_stride, r->layers, true, zs,
                 z->layout.size_B) &&
          (s ? inside(r->stencil.base, r->stencil.stride, r->layers, false, ss,
                      s->layout.size_B) &&
                  inside(r->stencil.comp_base, r->stencil.comp_stride,
                         r->layers, true, ss, s->layout.size_B)
             : !r->stencil.base);
}

static bool
test(struct pipe_context *pctx, unsigned c, void *write_depth, void *no_depth)
{
   context = cases[c].name;
   struct agx_context *ctx = agx_context(pctx);
   const unsigned size = cases[c].size;
   const unsigned colors = cases[c].color_layers, zs = cases[c].zs_layers;
   const bool m5 = agx_chip_g17_m5(agx_device(pctx->screen)->chip);
   const bool stencil =
      util_format_is_depth_and_stencil(cases[c].zs_format);
   struct pipe_framebuffer_state fb = {
      .width = size,
      .height = size,
      .layers = colors,
      .nr_cbufs = 1,
      .cbufs[0] = create_surface(pctx->screen, PIPE_FORMAT_R8G8B8A8_UNORM,
                                 PIPE_BIND_RENDER_TARGET, size, colors),
      .zsbuf = create_surface(pctx->screen, cases[c].zs_format,
                              PIPE_BIND_DEPTH_STENCIL, size, zs),
   };
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->bind_depth_stencil_alpha_state(
      pctx, cases[c].depth_test ? write_depth : no_depth);
   num_renders = 0;

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 3};
   const union pipe_color_union color = {.f = {0.1, 0.2, 0.3, 0.4}};

   /* The layers that the clear reaches in renders or in batches to come. M5
    * renders each layer on its own. */
   unsigned cleared_color = 0, cleared_depth = 0, cleared_stencil = 0;
   if (cases[c].depth_test) {
      pctx->clear(pctx, C0 | Z | (stencil ? S : 0), ~0u, 0xff, NULL, &color,
                  0.25, 0x5a);
      CHECK(util_framebuffer_get_num_layers(&ctx->framebuffer) == colors &&
            ctx->framebuffer.zsbuf.texture == fb.zsbuf.texture);
      for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i) {
         if (!BITSET_TEST(ctx->batches.active, i))
            continue;
         struct agx_batch *b = &ctx->batches.slots[i];
         if (agx_batch_is_compute(b))
            continue;
         const unsigned layers = util_framebuffer_get_num_layers(&b->key);
         const bool fewer = b->key.zsbuf.texture && (b->clear & (Z | S)) &&
                            zs < layers;
         cleared_color += b->clear & C0 ? (fewer ? zs : layers) : 0;
         cleared_depth += b->clear & Z ? MIN2(layers, zs) : 0;
         cleared_stencil += b->clear & S ? MIN2(layers, zs) : 0;
      }
   }
   const bool clear_ok =
      m5 || !cases[c].depth_test ||
      (cleared_color == colors && cleared_depth == zs &&
       cleared_stencil == (stencil ? zs : 0));

   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);

   /* The render of the draw must not take a clear of more layers than it has. */
   const struct agx_batch *batch = ctx->batch;
   CHECK(m5 || (batch && batch->draws == 1 && !batch->native_rejected &&
                !batch->draws_refused));
   const bool apart = m5 || zs == colors || !(batch->clear & C0);
   pctx->flush(pctx, NULL, 0);

   /* The draw is in the last render. One before it may decompress depth. */
   const bool depth = num_renders && renders[num_renders - 1].depth.base;
   unsigned out = 0, most = 0;
   for (unsigned i = 0; i < num_renders; ++i) {
      const struct drm_asahi_cmd_render *r = &renders[i];
      out += !zls_inside(r, agx_resource(fb.zsbuf.texture));
      most = MAX2(most, r->layers);
   }
   const unsigned draw_layers = cases[c].depth_test ? zs : colors;
   const bool ok = num_renders && !out && clear_ok && apart &&
                   depth == cases[c].depth_test &&
                   (m5 || renders[num_renders - 1].layers == draw_layers);
   printf("%s: %s: %u of %u renders go past depth or stencil, clear of %u "
          "colour, %u depth, %u stencil layers%s, up to %u layers\n",
          ok ? "ok" : "FAIL", context, out, num_renders, cleared_color,
          cleared_depth, cleared_stencil, apart ? "" : " joins the draw", most);

   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pipe_resource_reference(&fb.cbufs[0].texture, NULL);
   pipe_resource_reference(&fb.zsbuf.texture, NULL);
   return ok;
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   const struct pipe_screen_config config = {.options = &cache,
                                             .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_device *dev = agx_device(screen);
   real_submit = dev->ops.submit;
   dev->ops.submit = capture_submit;

   void *vs = create_vs(pctx), *fs = create_fs(pctx);
   void *ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   void *rs = pctx->create_rasterizer_state(
      pctx, &(struct pipe_rasterizer_state){
               .fill_front = PIPE_POLYGON_MODE_FILL,
               .fill_back = PIPE_POLYGON_MODE_FILL,
               .cull_face = PIPE_FACE_NONE,
               .multisample = true,
               .depth_clip_near = true,
               .depth_clip_far = true,
            });
   void *blend = pctx->create_blend_state(
      pctx, &(struct pipe_blend_state){.rt[0].colormask = PIPE_MASK_RGBA});
   void *no_depth = pctx->create_depth_stencil_alpha_state(
      pctx, &(struct pipe_depth_stencil_alpha_state){0});
   void *write_depth = pctx->create_depth_stencil_alpha_state(
      pctx, &(struct pipe_depth_stencil_alpha_state){
               .depth_enabled = true,
               .depth_writemask = true,
               .depth_func = PIPE_FUNC_LEQUAL,
            });
   CHECK(vs && fs && ve && rs && blend && no_depth && write_depth);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_blend_state(pctx, blend);
   pctx->set_viewport_states(
      pctx, 0, 1, &(struct pipe_viewport_state){
                     .scale = {16, 16, 0.5},
                     .translate = {16, 16, 0.5},
                  });
   pctx->set_sample_mask(pctx, ~0u);

   bool ok = true;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i)
      ok &= test(pctx, i, write_depth, no_depth);
   context = "";

   dev->ops.submit = real_submit;
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->delete_blend_state(pctx, blend);
   pctx->delete_depth_stencil_alpha_state(pctx, no_depth);
   pctx->delete_depth_stencil_alpha_state(pctx, write_depth);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   return ok ? 0 : 1;
}
