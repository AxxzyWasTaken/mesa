/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* gl_PointCoord, and the texture coordinates that it replaces in point sprites,
 * come from the rasterizer. No vertex shader writes them. Draw with fragment
 * shaders that read them alone and with other inputs. Check that the driver
 * sends the draws, and where each input comes from. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define SIZE  64
#define PNTC  VARYING_BIT_PNTC
#define TEX0  VARYING_BIT_TEX0
#define COLOR VARYING_BIT_VAR(0)

/* reads: the inputs of the fragment shader. mode: how COLOR interpolates.
 * replace: whether point sprites replace TEX0. */
static const struct {
   const char *name;
   enum mesa_prim prim;
   uint64_t writes, reads;
   enum glsl_interp_mode mode;
   bool reads_z, replace;
} cases[] = {
   {"alone", MESA_PRIM_POINTS, 0, PNTC},
   {"beside an unread output", MESA_PRIM_POINTS, COLOR, PNTC},
   {"and depth", MESA_PRIM_POINTS, 0, PNTC, .reads_z = true},
   {"and a smooth input", MESA_PRIM_POINTS, COLOR, PNTC | COLOR,
    INTERP_MODE_SMOOTH},
   {"and a flat input", MESA_PRIM_POINTS, COLOR, PNTC | COLOR,
    INTERP_MODE_FLAT},
   {"and a noperspective input", MESA_PRIM_POINTS, COLOR, PNTC | COLOR,
    INTERP_MODE_NOPERSPECTIVE},
   {"and a smooth input and depth", MESA_PRIM_POINTS, COLOR, PNTC | COLOR,
    INTERP_MODE_SMOOTH, .reads_z = true},
   {"in a triangle", MESA_PRIM_TRIANGLES, COLOR, PNTC | COLOR,
    INTERP_MODE_SMOOTH},
   {"alone in a triangle", MESA_PRIM_TRIANGLES, 0, PNTC},
   {"in a sprite", MESA_PRIM_POINTS, 0, TEX0, .replace = true},
   {"in a sprite with a color", MESA_PRIM_POINTS, COLOR, TEX0 | COLOR,
    INTERP_MODE_SMOOTH, .replace = true},
   {"in place of a written coordinate", MESA_PRIM_POINTS, TEX0 | COLOR,
    TEX0 | COLOR, INTERP_MODE_SMOOTH, .replace = true},
   {"not in a triangle's texture", MESA_PRIM_TRIANGLES, TEX0 | COLOR,
    TEX0 | COLOR, INTERP_MODE_SMOOTH, .replace = true},
};

/* Both shaders are a program's own, not the driver's: only those get the
 * driver's variants for uniform colors. */
static nir_shader *
build_vs(uint64_t writes)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "corners");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, id, 1));
   nir_def *y = nir_u2f32(&b, nir_ushr_imm(&b, id, 1));
   nir_def *pos = nir_vec4(&b, x, y, nir_imm_float(&b, 0.0),
                           nir_imm_float(&b, 1.0));
   unsigned base = 0;
   u_foreach_bit64(slot, writes | VARYING_BIT_POS) {
      nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = base++,
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics.location = slot,
                       .io_semantics.num_slots = 1);
   }
   b.shader->info.internal = false;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_fs(unsigned c)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "sum");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *sum = nir_imm_vec4(&b, 0, 0, 0, 1);
   if (cases[c].reads_z) {
      nir_def *z = nir_channel(&b, nir_load_frag_coord(&b), 2);
      sum = nir_fadd(&b, sum, nir_replicate(&b, z, 4));
   }

   unsigned base = 0;
   u_foreach_bit64(slot, cases[c].reads) {
      const enum glsl_interp_mode mode =
         slot == VARYING_SLOT_VAR0 ? cases[c].mode : INTERP_MODE_SMOOTH;
      const unsigned size = slot == VARYING_SLOT_PNTC ? 2 : 4;
      const nir_io_semantics sem = {.location = slot, .num_slots = 1};
      nir_def *in;
      if (mode == INTERP_MODE_FLAT) {
         in = nir_load_input(&b, size, 32, zero, .base = base++,
                             .dest_type = nir_type_float32,
                             .io_semantics = sem);
      } else {
         nir_def *bary = nir_load_barycentric_pixel(&b, 32,
                                                    .interp_mode = mode);
         in = nir_load_interpolated_input(&b, size, 32, bary, zero,
                                          .base = base++,
                                          .dest_type = nir_type_float32,
                                          .io_semantics = sem);
      }
      sum = nir_fadd(&b, sum, nir_pad_vector_imm_int(&b, in, 0, 4));
   }
   nir_store_output(&b, sum, zero, .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);
   b.shader->info.internal = false;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

/* The table that links the draw's inputs, for the hardware */
static const struct agx_cf_binding_packed *
linked_bindings(struct agx_batch *batch)
{
   util_dynarray_foreach(&batch->pipeline_pool.bos, struct agx_bo *, bo) {
      const uint64_t start = (*bo)->va->addr;
      if (batch->varyings >= start && batch->varyings < start + (*bo)->size) {
         return (void *)((uint8_t *)agx_bo_map(*bo) +
                         (batch->varyings - start) +
                         AGX_CF_BINDING_HEADER_LENGTH);
      }
   }
   return NULL;
}

static bool
draw(struct pipe_context *pctx, unsigned c)
{
   void *vs = pctx->create_vs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_vs(cases[c].writes)});
   void *fs = pctx->create_fs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_fs(c)});
   void *rs = pctx->create_rasterizer_state(
      pctx, &(struct pipe_rasterizer_state){
               .half_pixel_center = true,
               .depth_clip_near = true,
               .depth_clip_far = true,
               .point_quad_rasterization = true,
               .sprite_coord_enable = cases[c].replace,
               .point_size = 4,
               .line_width = 1,
            });
   CHECK(vs && fs && rs);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);
   pctx->bind_rasterizer_state(pctx, rs);

   const struct pipe_draw_info info = {.mode = cases[c].prim,
                                       .instance_count = 1};
   const struct pipe_draw_start_count_bias range = {.count = 3};
   pctx->draw_vbo(pctx, &info, 0, NULL, &range, 1);

   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);
   bool ok = batch->draws && !batch->draws_refused && !batch->native_rejected;
   if (!ok)
      printf("not drawn: %s\n", cases[c].name);

   if (ok) {
      const struct agx_cf_binding_packed *linked = linked_bindings(batch);
      const struct agx_varyings_fs *cf = &ctx->linked.fs->cf;
      uint64_t seen = 0;
      CHECK(linked);
      for (unsigned i = 0; i < cf->nr_bindings; ++i) {
         const gl_varying_slot slot = cf->bindings[i].slot;
         if (slot == VARYING_SLOT_POS)
            continue;

         const bool point =
            slot == VARYING_SLOT_PNTC ||
            (slot == VARYING_SLOT_TEX0 && cases[c].replace &&
             cases[c].prim == MESA_PRIM_POINTS);
         agx_unpack(NULL, linked[i].opaque, CF_BINDING, binding);
         if (binding.source != (point ? AGX_COEFFICIENT_SOURCE_POINT_COORD
                                      : AGX_COEFFICIENT_SOURCE_VARYING)) {
            printf("slot %u comes from source %u: %s\n", slot, binding.source,
                   cases[c].name);
            ok = false;
         }
         seen |= BITFIELD64_BIT(slot);
      }
      CHECK(seen == cases[c].reads);
   }

   pctx->flush(pctx, NULL, 0);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_rasterizer_state(pctx, rs);
   return ok;
}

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
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = screen->resource_create(screen, &templ),
                   .format = templ.format},
   };
   CHECK(fb.cbufs[0].texture);
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1,
                             &(struct pipe_viewport_state){
                                .scale = {SIZE / 2, SIZE / 2, 0.5},
                                .translate = {SIZE / 2, SIZE / 2, 0.5},
                             });
   void *blend = pctx->create_blend_state(
      pctx, &(struct pipe_blend_state){.rt[0].colormask = PIPE_MASK_RGBA});
   void *zsa = pctx->create_depth_stencil_alpha_state(
      pctx, &(struct pipe_depth_stencil_alpha_state){0});
   void *ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   CHECK(blend && zsa && ve);
   pctx->bind_blend_state(pctx, blend);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa);
   pctx->bind_vertex_elements_state(pctx, ve);

   unsigned wrong = 0;
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c)
      wrong += !draw(pctx, c);
   CHECK(wrong == 0);

   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->delete_blend_state(pctx, blend);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   pctx->delete_vertex_elements_state(pctx, ve);
   pipe_resource_reference(&fb.cbufs[0].texture, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   return 0;
}
