/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * What the units of glPolygonOffset() become (run under the no-op DRM shim, one
 * run per chip).
 *
 * The hardware counts the constant part of a depth bias in steps of a float,
 * or, if the render has DRM_ASAHI_RENDER_DBIAS_IS_INT, in parts of the whole
 * depth range. The number is in the state of the draw and the flag in the
 * render, so look at both. If they do not match, one unit moves the depth from
 * one end of the range to the other.
 */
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

#define SIZE 64

/* The record of a bias, the same on all chips */
struct bias_record {
   float constant, slope, clamp;
};

/* One unit is two steps. A step of D16 is 1 / 2^16 of the range, and the driver
 * has to say so. The hardware works out the step of a float itself. */
static const struct depth_format {
   const char *name;
   enum pipe_format format;
   bool is_int;
   float unit;
} formats[] = {
   {"D16", PIPE_FORMAT_Z16_UNORM, true, 2.0f / 65536.0f},
   {"D24", PIPE_FORMAT_Z24X8_UNORM, false, 2.0f},
   {"D32F", PIPE_FORMAT_Z32_FLOAT, false, 2.0f},
   {"D24S8", PIPE_FORMAT_Z24_UNORM_S8_UINT, false, 2.0f},
   {"D32FS8", PIPE_FORMAT_Z32_FLOAT_S8X24_UINT, false, 2.0f},
};

/* With 0 there is only a slope, which must not move a flat surface. */
static const float units[] = {1, -1, 2, 4, -4, 100, 4096, 0.25f, 0};

static unsigned failures, checked;

static int (*real_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *);
static uint32_t render_flags[8];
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
      struct drm_asahi_cmd_render render = {0};
      memcpy(&render, data + i + sizeof(h), MIN2(h.size, sizeof(render)));
      CHECK(num_renders < ARRAY_SIZE(render_flags));
      render_flags[num_renders++] = render.flags;
   }
   return real_submit(dev, submit, virt);
}

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "vs");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, id, 1));
   nir_def *y = nir_u2f32(&b, nir_ushr_imm(&b, id, 1));
   nir_def *pos =
      nir_vec4(&b, x, y, nir_imm_float(&b, 0.0), nir_imm_float(&b, 1.0));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

static nir_shader *
build_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs");
   nir_store_output(&b, nir_imm_vec4(&b, 0.25, 0.5, 0.75, 1.0),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = FRAG_RESULT_DATA0,
                       .num_slots = 1,
                    });
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static struct pipe_resource *
create_image(struct pipe_screen *screen, enum pipe_format format, unsigned bind)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = format,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .bind = bind,
   };
   struct pipe_resource *image = screen->resource_create(screen, &templ);
   CHECK(image);
   return image;
}

static void
set_target(struct pipe_context *pctx, struct pipe_resource *color,
           struct pipe_resource *zs)
{
   const struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = color, .format = color->format},
      .zsbuf = {.texture = zs, .format = zs->format},
   };
   pctx->set_framebuffer_state(pctx, &fb);
}

/* A slope and a clamp that no other state has, to find the record by them */
static struct pipe_rasterizer_state
rasterizer(float offset_units)
{
   static unsigned nr;
   nr++;
   return (struct pipe_rasterizer_state){
      .fill_front = PIPE_POLYGON_MODE_FILL,
      .fill_back = PIPE_POLYGON_MODE_FILL,
      .cull_face = PIPE_FACE_NONE,
      .multisample = true,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .offset_tri = true,
      .offset_units = offset_units,
      .offset_scale = 1.1f + nr / 1024.0f,
      .offset_clamp = 0.3f + nr / 1024.0f,
   };
}

/* The state of M1 to M4 and A18 Pro has the records in an array of the batch,
 * and that of M5 and M6 in the memory of the batch. */
static unsigned
look_at(const void *data, size_t size, const struct pipe_rasterizer_state *rs,
        float want, const char *name)
{
   unsigned found = 0;
   struct bias_record record;
   for (size_t i = 0; i + sizeof(record) <= size; i += 4) {
      memcpy(&record, (const uint8_t *)data + i, sizeof(record));
      if (record.slope != rs->offset_scale || record.clamp != rs->offset_clamp)
         continue;
      found++;
      if (record.constant != want) {
         printf("FAIL %s, %g units: the record has %.9g and not %.9g\n", name,
                rs->offset_units, record.constant, want);
         failures++;
      }
   }
   return found;
}

static void
draw(struct pipe_context *pctx, const struct depth_format *f,
     const struct pipe_rasterizer_state *rs, const char *name)
{
   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias range = {.count = 3};
   pctx->draw_vbo(pctx, &info, 0, NULL, &range, 1);

   struct agx_batch *batch = agx_get_batch(agx_context(pctx));
   CHECK(batch && batch->draws && !batch->native_rejected &&
         !batch->draws_refused);

   const float want = rs->offset_units * f->unit;
   unsigned found = look_at(batch->depth_bias.data, batch->depth_bias.size, rs,
                            want, name);
   util_dynarray_foreach(&batch->pool.bos, struct agx_bo *, bo)
      found += look_at(agx_bo_map(*bo), (*bo)->size, rs, want, name);
   if (!found) {
      printf("FAIL %s, %g units: no record\n", name, rs->offset_units);
      failures++;
   }
   checked++;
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

   void *vs = pctx->create_vs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_vs()});
   void *fs = pctx->create_fs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_fs()});
   void *ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   void *blend = pctx->create_blend_state(
      pctx, &(struct pipe_blend_state){.rt[0].colormask = PIPE_MASK_RGBA});
   void *zsa = pctx->create_depth_stencil_alpha_state(
      pctx, &(struct pipe_depth_stencil_alpha_state){
               .depth_enabled = true,
               .depth_writemask = true,
               .depth_func = PIPE_FUNC_LEQUAL,
            });
   CHECK(vs && fs && ve && blend && zsa);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->bind_blend_state(pctx, blend);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa);
   pctx->set_viewport_states(pctx, 0, 1,
                             &(struct pipe_viewport_state){
                                .scale = {SIZE / 2, SIZE / 2, 0.5},
                                .translate = {SIZE / 2, SIZE / 2, 0.5},
                             });
   pctx->set_sample_mask(pctx, ~0u);

   /* The same state for all depth buffers, for later */
   const struct pipe_rasterizer_state same = rasterizer(3);
   void *same_cso = pctx->create_rasterizer_state(pctx, &same);
   CHECK(same_cso);
   pctx->bind_rasterizer_state(pctx, same_cso);

   struct pipe_resource *color[ARRAY_SIZE(formats)];
   struct pipe_resource *zs[ARRAY_SIZE(formats)];
   for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
      color[f] = create_image(screen, PIPE_FORMAT_R8G8B8A8_UNORM,
                              PIPE_BIND_RENDER_TARGET);
      zs[f] = create_image(screen, formats[f].format, PIPE_BIND_DEPTH_STENCIL);
   }

   const union pipe_color_union black = {0};
   void *rs_cso[ARRAY_SIZE(formats)][ARRAY_SIZE(units)];

   /* Several draws in each render, and the flag of the render */
   for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
      set_target(pctx, color[f], zs[f]);
      pctx->clear(pctx, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, ~0u, 0xff, NULL,
                  &black, 1.0, 0);
      for (unsigned u = 0; u < ARRAY_SIZE(units); ++u) {
         const struct pipe_rasterizer_state rs = rasterizer(units[u]);
         rs_cso[f][u] = pctx->create_rasterizer_state(pctx, &rs);
         CHECK(rs_cso[f][u]);
         pctx->bind_rasterizer_state(pctx, rs_cso[f][u]);
         draw(pctx, &formats[f], &rs, formats[f].name);
      }

      num_renders = 0;
      pctx->flush(pctx, NULL, 0);
      CHECK(num_renders == 1);
      if (!!(render_flags[0] & DRM_ASAHI_RENDER_DBIAS_IS_INT) !=
          formats[f].is_int) {
         printf("FAIL %s: the flags of the render are %#x\n", formats[f].name,
                render_flags[0]);
         failures++;
      }
   }

   /* The same rasterizer state with one depth buffer after the other, and then
    * back to the first one, whose render is still open. */
   pctx->bind_rasterizer_state(pctx, same_cso);
   static const unsigned order[] = {2, 0, 2, 0, 1};
   for (unsigned i = 0; i < ARRAY_SIZE(order); ++i) {
      set_target(pctx, color[order[i]], zs[order[i]]);
      char name[80];
      snprintf(name, sizeof(name), "%s, change %u of the depth buffer",
               formats[order[i]].name, i);
      draw(pctx, &formats[order[i]], &same, name);
   }
   num_renders = 0;
   pctx->flush(pctx, NULL, 0);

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
   pctx->delete_rasterizer_state(pctx, same_cso);
   pctx->delete_blend_state(pctx, blend);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
      for (unsigned u = 0; u < ARRAY_SIZE(units); ++u)
         pctx->delete_rasterizer_state(pctx, rs_cso[f][u]);
      pipe_resource_reference(&color[f], NULL);
      pipe_resource_reference(&zs[f], NULL);
   }
   const char *chip = agx_chip_name(dev->chip);
   printf("%s: %u draws, %u failures\n", chip, checked, failures);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   return failures ? 1 : 0;
}
