/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Draw triangles of which only the edges or the corners are visible
 * (glPolygonMode), and check that the draw goes out with that mode, and with the
 * line width for edges or the point size for corners. Both use the same field.
 * Filled triangles and points must send there what they always have.
 * Lines and points must go out as well, whatever the mode says (run under the
 * no-op DRM shim, one run per chip). */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/lib/agx_hal200_draw_state.h"
#include "aurora/lib/agx_ppp.h"
#include "aurora/lib/agx_ppp_hal300_graphics_core.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

static const char *context = "";
static unsigned samples;

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %ux, %s: %s\n", __FILE__, __LINE__, samples,  \
                 context, #expr);                                              \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define SIZE 64

/* What the last draw has sent, for the front and the back of triangles */
struct face {
   unsigned mode, line_width;
};
static struct face faces[2];

/* M3, M4 and A18 Pro */
bool __real_agx_hal200_draw_state_pack_bind_group(
   enum agx_chip chip, const struct agx_hal200_draw_state *state,
   struct agx_hal200_draw_state_packed *out);
bool __wrap_agx_hal200_draw_state_pack_bind_group(
   enum agx_chip chip, const struct agx_hal200_draw_state *state,
   struct agx_hal200_draw_state_packed *out);

bool
__wrap_agx_hal200_draw_state_pack_bind_group(
   enum agx_chip chip, const struct agx_hal200_draw_state *state,
   struct agx_hal200_draw_state_packed *out)
{
   faces[0] = faces[1] = (struct face){state->polygon_mode, state->line_width};
   return __real_agx_hal200_draw_state_pack_bind_group(chip, state, out);
}

/* M5 and M6. Their two packers don't take the same fields, so look at the words
 * that come out. */
bool __real_agx_ppp_hal300_graphics_core_pack(
   enum agx_chip chip, const struct agx_ppp_hal300_graphics_fields *fields,
   struct agx_ppp_hal300_graphics_core *out);
bool __wrap_agx_ppp_hal300_graphics_core_pack(
   enum agx_chip chip, const struct agx_ppp_hal300_graphics_fields *fields,
   struct agx_ppp_hal300_graphics_core *out);

bool
__wrap_agx_ppp_hal300_graphics_core_pack(
   enum agx_chip chip, const struct agx_ppp_hal300_graphics_fields *fields,
   struct agx_ppp_hal300_graphics_core *out)
{
   if (!__real_agx_ppp_hal300_graphics_core_pack(chip, fields, out))
      return false;

   uint32_t primary[4];
   memcpy(primary, out->bytes + out->offsets[4], sizeof(primary));
   CHECK(primary[0] == 0x020000e0);
   for (unsigned i = 0; i < 2; ++i) {
      faces[i].mode = (primary[2 + i] >> 18) & 3;
      faces[i].line_width = (primary[2 + i] >> 8) & 0xff;
   }
   return true;
}

static const uint8_t *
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

/* M1 and M2: the stream points to the records. A draw leaves out those that
 * stay the same. */
static void
read_records(struct agx_batch *batch, const uint8_t *cur)
{
   bool any = false;
   while (cur < batch->vdm.current) {
      uint32_t word;
      memcpy(&word, cur, sizeof(word));
      if (word >> 29 == AGX_VDM_BLOCK_TYPE_BARRIER) {
         cur += AGX_VDM_BARRIER_LENGTH;
         continue;
      }
      if (word >> 29 == AGX_VDM_BLOCK_TYPE_VDM_STATE_UPDATE) {
         agx_unpack(stderr, cur, VDM_STATE, state);
         if (state.restart_index_present) {
            cur += AGX_VDM_STATE_LENGTH + AGX_VDM_STATE_RESTART_INDEX_LENGTH;
            continue;
         }
         /* The vertex shader, filled up to 8 bytes */
         cur += ALIGN_POT(AGX_VDM_STATE_LENGTH +
                             AGX_VDM_STATE_VERTEX_SHADER_WORD_0_LENGTH +
                             AGX_VDM_STATE_VERTEX_SHADER_WORD_1_LENGTH +
                             AGX_VDM_STATE_VERTEX_OUTPUTS_LENGTH +
                             AGX_VDM_STATE_VERTEX_UNKNOWN_LENGTH,
                          8);
         continue;
      }
      if (word >> 29 != AGX_VDM_BLOCK_TYPE_PPP_STATE_UPDATE)
         break;

      agx_unpack(stderr, cur, PPP_STATE, state);
      cur += AGX_PPP_STATE_LENGTH;
      const uint8_t *records = batch_data(
         batch, ((uint64_t)state.pointer_hi << 32) | state.pointer_lo,
         state.size_words * 4);
      agx_unpack(stderr, records, PPP_HEADER, header);
      CHECK(agx_ppp_update_size(&header) == state.size_words * 4);
      any = true;

      /* What comes before each of them */
      struct AGX_PPP_HEADER before = {
         .fragment_control = header.fragment_control,
         .fragment_control_2 = header.fragment_control_2,
      };
      if (header.fragment_front_face) {
         agx_unpack(stderr, records + agx_ppp_update_size(&before),
                    FRAGMENT_FACE, face);
         faces[0] = (struct face){face.polygon_mode, face.line_width};
      }
      before.fragment_front_face = header.fragment_front_face;
      before.fragment_front_face_2 = header.fragment_front_face_2;
      before.fragment_front_stencil = header.fragment_front_stencil;
      if (header.fragment_back_face) {
         agx_unpack(stderr, records + agx_ppp_update_size(&before),
                    FRAGMENT_FACE, face);
         faces[1] = (struct face){face.polygon_mode, face.line_width};
      }
   }
   CHECK(any);
}

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "triangle");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, id, 1));
   nir_def *y = nir_u2f32(&b, nir_ushr_imm(&b, id, 1));
   nir_def *pos =
      nir_vec4(&b, nir_fmul_imm(&b, x, 0.7), nir_fmul_imm(&b, y, 0.6),
               nir_imm_float(&b, 0.0), nir_imm_float(&b, 1.0));
   /* The geometry shader gets its inputs from this list. */
   nir_variable *out = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_store_var(&b, out, pos, 0xf);
   nir_variable *color = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_VAR0, glsl_vec4_type());
   nir_store_var(&b, color, nir_vec4(&b, x, y, x, nir_imm_float(&b, 1.0)), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

/* Outputs the triangle that comes in */
static nir_shader *
build_gs(void)
{
   nir_shader *vs = build_vs();
   nir_shader *gs =
      nir_create_passthrough_gs(&agx_nir_options, vs, MESA_PRIM_TRIANGLES,
                                MESA_PRIM_TRIANGLE_STRIP, false, false, false);
   ralloc_free(vs);
   CHECK(gs->info.outputs_written == (VARYING_BIT_POS | VARYING_BIT_VAR(0)));
   nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
   return gs;
}

static nir_shader *
build_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "color");
   nir_def *bary = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *color = nir_load_interpolated_input(
      &b, 4, 32, bary, nir_imm_int(&b, 0), .base = 0,
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_store_output(&b, color,
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = FRAG_RESULT_DATA0,
                       .num_slots = 1,
                    });
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

/* All in one render, so that each of them has to change what the one before has
 * left. */
static const struct {
   const char *name;
   enum mesa_prim prim;
   unsigned fill;
   enum agx_polygon_mode mode;
   bool geometry_shader;
} draws[] = {
   {"filled", MESA_PRIM_TRIANGLES, PIPE_POLYGON_MODE_FILL,
    AGX_POLYGON_MODE_FILL},
   {"edges", MESA_PRIM_TRIANGLES, PIPE_POLYGON_MODE_LINE,
    AGX_POLYGON_MODE_LINE},
   {"corners", MESA_PRIM_TRIANGLES, PIPE_POLYGON_MODE_POINT,
    AGX_POLYGON_MODE_POINT},
   {"filled after corners", MESA_PRIM_TRIANGLES, PIPE_POLYGON_MODE_FILL,
    AGX_POLYGON_MODE_FILL},
   {"line", MESA_PRIM_LINES, PIPE_POLYGON_MODE_FILL, AGX_POLYGON_MODE_FILL},
   {"corners after a line", MESA_PRIM_TRIANGLES, PIPE_POLYGON_MODE_POINT,
    AGX_POLYGON_MODE_POINT},
   {"edges after corners", MESA_PRIM_TRIANGLE_STRIP, PIPE_POLYGON_MODE_LINE,
    AGX_POLYGON_MODE_LINE},
   {"line in mode line", MESA_PRIM_LINES, PIPE_POLYGON_MODE_LINE,
    AGX_POLYGON_MODE_LINE},
   {"point in mode line", MESA_PRIM_POINTS, PIPE_POLYGON_MODE_LINE,
    AGX_POLYGON_MODE_LINE},
   {"line in mode point", MESA_PRIM_LINES, PIPE_POLYGON_MODE_POINT,
    AGX_POLYGON_MODE_POINT},
   /* From here on only the kind of primitive changes, not the mode. */
   {"corners after that line", MESA_PRIM_TRIANGLES, PIPE_POLYGON_MODE_POINT,
    AGX_POLYGON_MODE_POINT},
   {"line after those corners", MESA_PRIM_LINES, PIPE_POLYGON_MODE_POINT,
    AGX_POLYGON_MODE_POINT},
   {"point in mode point", MESA_PRIM_POINTS, PIPE_POLYGON_MODE_POINT,
    AGX_POLYGON_MODE_POINT},
   {"filled after a point", MESA_PRIM_TRIANGLES, PIPE_POLYGON_MODE_FILL,
    AGX_POLYGON_MODE_FILL},
   {"filled, geometry shader", MESA_PRIM_TRIANGLES, PIPE_POLYGON_MODE_FILL,
    AGX_POLYGON_MODE_FILL, true},
   {"corners, geometry shader", MESA_PRIM_TRIANGLES, PIPE_POLYGON_MODE_POINT,
    AGX_POLYGON_MODE_POINT, true},
   {"edges, geometry shader", MESA_PRIM_TRIANGLES, PIPE_POLYGON_MODE_LINE,
    AGX_POLYGON_MODE_LINE, true},
   {"filled at the end", MESA_PRIM_TRIANGLES, PIPE_POLYGON_MODE_FILL,
    AGX_POLYGON_MODE_FILL},
};

static void
check(struct pipe_context *pctx, void *rs[], void *gs)
{
   struct agx_context *ctx = agx_context(pctx);
   const enum agx_chip chip = agx_device(pctx->screen)->chip;
   const bool stream =
      !agx_chip_native_agx3(chip) && !agx_chip_hal300_path(chip);
   /* What stands in the field if the draw doesn't use it: 1 pixel on M6, nothing
    * on M5, and the line width on all others */
   const unsigned unused = agx_chip_is_agx3d(chip)      ? 0xf
                           : agx_chip_hal300_path(chip) ? 0
                                                        : 0x2f;
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *image =
      pctx->screen->resource_create(pctx->screen, &templ);
   CHECK(image);
   const struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = image, .format = templ.format},
   };
   pctx->set_framebuffer_state(pctx, &fb);
   const union pipe_color_union color = {.f = {0.1, 0.2, 0.3, 0.4}};
   pctx->clear(pctx, PIPE_CLEAR_COLOR0, ~0u, 0, NULL, &color, 0, 0);

   bool has_gs = false;
   for (unsigned i = 0; i < ARRAY_SIZE(draws); ++i) {
      context = draws[i].name;
      pctx->bind_rasterizer_state(pctx, rs[draws[i].fill]);
      if (draws[i].geometry_shader != has_gs) {
         has_gs = draws[i].geometry_shader;
         pctx->bind_gs_state(pctx, has_gs ? gs : NULL);
      }
      struct agx_batch *batch = agx_get_batch(ctx);
      const unsigned before = batch->draws;
      const uint8_t *state = batch->vdm.current;
      const struct pipe_draw_info info = {
         .mode = draws[i].prim,
         .instance_count = 1,
      };
      const struct pipe_draw_start_count_bias draw = {
         .count = draws[i].prim == MESA_PRIM_POINTS  ? 1
                  : draws[i].prim == MESA_PRIM_LINES ? 2
                                                     : 3,
      };
      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
      CHECK(ctx->batch == batch && batch->draws == before + 1);
      CHECK(!batch->native_rejected && !batch->draws_refused);
      if (stream)
         read_records(batch, state);

      const bool triangles =
         u_reduced_prim(draws[i].prim) == MESA_PRIM_TRIANGLES;
      const bool lines = draws[i].prim == MESA_PRIM_LINES ||
                         (triangles && draws[i].fill == PIPE_POLYGON_MODE_LINE);
      const bool corners =
         triangles && draws[i].fill == PIPE_POLYGON_MODE_POINT;
      printf("%ux %-24s", samples, context);
      for (unsigned f = 0; f < 2; ++f) {
         printf(" mode %u width %#x", faces[f].mode, faces[f].line_width);
         CHECK(faces[f].mode == draws[i].mode);
         /* 3 and 5 pixels, in steps of 1/16 */
         CHECK(!lines || faces[f].line_width == 0x2f);
         CHECK(!corners || faces[f].line_width == 0x4f);
         CHECK(lines || corners || faces[f].line_width == unused);
      }
      puts("");
   }
   pctx->bind_gs_state(pctx, NULL);

   pctx->flush(pctx, NULL, 0);
   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pipe_resource_reference(&image, NULL);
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

   const struct pipe_shader_state vss = {.type = PIPE_SHADER_IR_NIR,
                                         .ir.nir = build_vs()};
   const struct pipe_shader_state fss = {.type = PIPE_SHADER_IR_NIR,
                                         .ir.nir = build_fs()};
   const struct pipe_shader_state gss = {.type = PIPE_SHADER_IR_NIR,
                                         .ir.nir = build_gs()};
   void *vs = pctx->create_vs_state(pctx, &vss);
   void *gs = pctx->create_gs_state(pctx, &gss);
   void *fs = pctx->create_fs_state(pctx, &fss);
   void *ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   const struct pipe_blend_state blend = {.rt[0].colormask = PIPE_MASK_RGBA};
   void *bs = pctx->create_blend_state(pctx, &blend);
   const struct pipe_depth_stencil_alpha_state zsa = {0};
   void *zs = pctx->create_depth_stencil_alpha_state(pctx, &zsa);
   CHECK(vs && gs && fs && ve && bs && zs);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->bind_blend_state(pctx, bs);
   pctx->bind_depth_stencil_alpha_state(pctx, zs);
   pctx->set_sample_mask(pctx, 0xf);
   const struct pipe_viewport_state viewport = {
      .scale = {SIZE / 2, SIZE / 2, 0.5},
      .translate = {SIZE / 2, SIZE / 2, 0.5},
   };
   pctx->set_viewport_states(pctx, 0, 1, &viewport);

   static const unsigned fills[] = {
      PIPE_POLYGON_MODE_FILL, PIPE_POLYGON_MODE_LINE, PIPE_POLYGON_MODE_POINT};
   void *rs[8] = {NULL};
   for (unsigned i = 0; i < ARRAY_SIZE(fills); ++i) {
      const struct pipe_rasterizer_state rast = {
         .fill_front = fills[i],
         .fill_back = fills[i],
         .line_width = 3.0f,
         .point_size = 5.0f,
         .half_pixel_center = true,
         .depth_clip_near = true,
         .depth_clip_far = true,
         .multisample = true,
      };
      assert(fills[i] < ARRAY_SIZE(rs));
      rs[fills[i]] = pctx->create_rasterizer_state(pctx, &rast);
      CHECK(rs[fills[i]]);
   }

   for (samples = 1; samples <= 4; samples *= 2)
      check(pctx, rs, gs);

   pctx->bind_rasterizer_state(pctx, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(fills); ++i)
      pctx->delete_rasterizer_state(pctx, rs[fills[i]]);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_gs_state(pctx, gs);
   pctx->delete_fs_state(pctx, fs);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->bind_blend_state(pctx, NULL);
   pctx->delete_blend_state(pctx, bs);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_depth_stencil_alpha_state(pctx, zs);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   puts("PASS");
   return 0;
}
