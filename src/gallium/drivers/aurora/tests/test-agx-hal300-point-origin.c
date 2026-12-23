/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Under the no-op DRM shim, draw MESA_PRIM_POINTS with upper-left and
 * lower-left sprite coordinate origins on HAL300 chips (M5 native and M6) and
 * verify the fragment PPP record encodes object type 4 (UV=01) vs 2 (UV=10),
 * including switching origin mid-batch.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "aurora/lib/agx3c_va.h"
#include "aurora/lib/agx_vdm_ppp_state_core.h"
#include "aurora/lib/agx_vdm_state_update_core.h"
#include "agx_bo.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define FRAGMENT_RECORD 0x02000062u

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "point origin vs");
   nir_store_output(&b,
                    nir_vec4(&b, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1);
   nir_store_output(&b, nir_imm_float(&b, 8.0f), nir_imm_int(&b, 0), .base = 1,
                    .write_mask = 0x1,
                    .io_semantics.location = VARYING_SLOT_PSIZ,
                    .io_semantics.num_slots = 1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "point origin fs");
   nir_def *bary = nir_load_barycentric_pixel(&b, 32,
                                              .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *pc = nir_load_interpolated_input(
      &b, 2, 32, bary, nir_imm_int(&b, 0), .base = 0,
      .io_semantics.location = VARYING_SLOT_PNTC,
      .io_semantics.num_slots = 1);
   nir_def *out = nir_vec4(&b, nir_channel(&b, pc, 0), nir_channel(&b, pc, 1),
                           nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_store_output(&b, out, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static const uint8_t *
batch_data(struct agx_batch *batch, uint64_t address, size_t size)
{
   util_dynarray_foreach(&batch->pool.bos, struct agx_bo *, bo) {
      const uint64_t base = (*bo)->va->addr;
      if (address >= base && address - base <= (*bo)->size &&
          size <= (*bo)->size - (address - base)) {
         const uint8_t *data = agx_bo_map(*bo);
         CHECK(data);
         return data + (address - base);
      }
   }
   return NULL;
}

static bool
find_fragment_record(struct agx_batch *batch, const uint8_t *start,
                     const uint8_t *end, uint32_t words[5])
{
   const enum agx_chip chip = agx_device(batch->ctx->base.screen)->chip;
   const uint8_t *cursor = start;
   for (; cursor + 4 <= end; cursor += 4) {
      uint32_t word;
      memcpy(&word, cursor, sizeof(word));
      if (word == AGX_VDM_STATE_UPDATE_HEADER)
         break;
   }
   cursor += AGX_VDM_STATE_UPDATE_LENGTH;

   bool found = false;
   for (; cursor + AGX_VDM_PPP_STATE_CORE_LENGTH <= end;
        cursor += AGX_VDM_PPP_STATE_CORE_LENGTH) {
      uint64_t address;
      uint32_t count;
      if (!agx_vdm_ppp_state_core_unpack(chip, cursor,
                                         AGX_VDM_PPP_STATE_CORE_LENGTH,
                                         &address, &count) ||
          !address || !count)
         break;
      const uint8_t *data =
         batch_data(batch, AGX_M5_DRIVER_BASE + address, count * 4);
      if (!data)
         break;
      uint32_t header;
      memcpy(&header, data, sizeof(header));
      if (header == FRAGMENT_RECORD && count == 5) {
         memcpy(words, data, 5 * sizeof(uint32_t));
         found = true;
      }
   }
   return found;
}

static void
draw_and_check(struct pipe_context *pipe, void *rast, const char *label,
               unsigned expected_obj_type)
{
   pipe->bind_rasterizer_state(pipe, rast);

   struct agx_context *ctx = agx_context(pipe);
   struct agx_batch *batch = agx_get_batch(ctx);
   const unsigned draws_before = batch->draws;
   const uint8_t *start = batch->vdm.current;
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_POINTS,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {.count = 1};
   pipe->draw_vbo(pipe, &info, 0, NULL, &draw, 1);
   CHECK(ctx->batch == batch && batch->draws == draws_before + 1);

   uint32_t words[5];
   CHECK(find_fragment_record(batch, start, batch->vdm.current, words));
   const unsigned front_obj = words[2] >> 28;
   const unsigned back_obj = words[3] >> 28;
   printf("%s: front=%u back=%u expected=%u\n", label, front_obj, back_obj,
          expected_obj_type);
   CHECK(front_obj == expected_obj_type && back_obj == expected_obj_type);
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
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &templ);
   CHECK(rt);

   struct pipe_surface cbuf = {
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .texture = rt,
   };
   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs = {cbuf},
   };
   pipe->set_framebuffer_state(pipe, &fb);

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   struct pipe_blend_state blend = {
      .rt[0].colormask = PIPE_MASK_RGBA,
   };
   void *blend_state = pipe->create_blend_state(pipe, &blend);
   struct pipe_depth_stencil_alpha_state zs = {0};
   void *zs_state = pipe->create_depth_stencil_alpha_state(pipe, &zs);
   void *ve = pipe->create_vertex_elements_state(pipe, 0, NULL);

   struct pipe_rasterizer_state rast_upper_templ = {
      .depth_clip_near = 1,
      .depth_clip_far = 1,
      .point_quad_rasterization = true,
      .point_size_per_vertex = true,
      .sprite_coord_mode = PIPE_SPRITE_COORD_UPPER_LEFT,
   };
   struct pipe_rasterizer_state rast_lower_templ = rast_upper_templ;
   rast_lower_templ.sprite_coord_mode = PIPE_SPRITE_COORD_LOWER_LEFT;
   void *rast_upper = pipe->create_rasterizer_state(pipe, &rast_upper_templ);
   void *rast_lower = pipe->create_rasterizer_state(pipe, &rast_lower_templ);

   struct pipe_shader_state vs_state = {.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_vs()};
   struct pipe_shader_state fs_state = {.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_fs()};
   void *vs = pipe->create_vs_state(pipe, &vs_state);
   void *fs = pipe->create_fs_state(pipe, &fs_state);
   CHECK(blend_state && zs_state && ve && rast_upper && rast_lower && vs && fs);

   pipe->bind_blend_state(pipe, blend_state);
   pipe->bind_depth_stencil_alpha_state(pipe, zs_state);
   pipe->bind_vertex_elements_state(pipe, ve);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   /* Switch sprite_coord_mode repeatedly within the same batch without
    * flushing in between. */
   draw_and_check(pipe, rast_upper, "upper-left-1", 4);
   draw_and_check(pipe, rast_lower, "lower-left-1", 2);
   draw_and_check(pipe, rast_upper, "upper-left-2", 4);
   draw_and_check(pipe, rast_lower, "lower-left-2", 2);

   pipe->flush(pipe, NULL, 0);
   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_fs_state(pipe, fs);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, rast_upper);
   pipe->delete_rasterizer_state(pipe, rast_lower);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_vertex_elements_state(pipe, ve);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_depth_stencil_alpha_state(pipe, zs_state);
   pipe->bind_blend_state(pipe, NULL);
   pipe->delete_blend_state(pipe, blend_state);
   pipe_resource_reference(&rt, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   puts("HAL300 point-origin checks passed (no GPU execution)");
   return 0;
}
