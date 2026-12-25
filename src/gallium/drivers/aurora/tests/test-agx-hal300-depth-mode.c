/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Under the no-op DRM shim, draw with different fragment shaders and read the
 * depth mode back from the fragment record of each draw. The mode tells the
 * hardware how a shader may change its depth, so whether a hidden fragment can
 * be left out before the shader runs. Only a shader that writes depth, or that
 * writes memory without early tests, may ask for less than "unchanged".
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "compiler/glsl_types.h"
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

/* First word of the record that holds the mode, in bits 22 and 23 of its third
 * and fourth word (front and back face). */
#define FRAGMENT_RECORD 0x02000062u

enum { ANY = 0, GREATER = 1, LESS = 2, UNCHANGED = 3 };

struct depth_case {
   const char *name;
   bool discard, depth, memory, early;
   enum gl_frag_depth_layout layout;
   unsigned mode;
   /* M6 only tells "unchanged" from "any". */
   unsigned mode_m6;
};

static const struct depth_case cases[] = {
   {"colour", .mode = UNCHANGED, .mode_m6 = UNCHANGED},
   {"colour-discard", .discard = true, .mode = UNCHANGED,
    .mode_m6 = UNCHANGED},
   {"depth-any", .depth = true, .mode = ANY, .mode_m6 = ANY},
   {"depth-greater", .depth = true, .layout = FRAG_DEPTH_LAYOUT_GREATER,
    .mode = GREATER, .mode_m6 = ANY},
   {"depth-less", .depth = true, .layout = FRAG_DEPTH_LAYOUT_LESS,
    .mode = LESS, .mode_m6 = ANY},
   {"memory-early", .memory = true, .early = true, .mode = UNCHANGED,
    .mode_m6 = UNCHANGED},
   {"memory-late", .memory = true, .mode = ANY, .mode_m6 = ANY},
   /* Late memory writes need the shader to run, whatever the layout says. */
   {"depth-greater-memory", .depth = true, .memory = true,
    .layout = FRAG_DEPTH_LAYOUT_GREATER, .mode = ANY, .mode_m6 = ANY},
   {"depth-less-memory", .depth = true, .memory = true,
    .layout = FRAG_DEPTH_LAYOUT_LESS, .mode = ANY, .mode_m6 = ANY},
   /* With early tests the shader's own depth has no effect. */
   {"depth-early", .depth = true, .early = true, .mode = UNCHANGED,
    .mode_m6 = UNCHANGED},
   {"depth-unchanged", .depth = true, .layout = FRAG_DEPTH_LAYOUT_UNCHANGED,
    .mode = UNCHANGED, .mode_m6 = ANY},
   /* The mode has to come back after a shader that needed another one. */
   {"colour-again", .mode = UNCHANGED, .mode_m6 = UNCHANGED},
};

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "depth mode vs");
   nir_def *id = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_store_output(&b,
                    nir_vec4(&b, id, id, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1);
   nir_store_output(&b, nir_vec4(&b, id, id, id, id), nir_imm_int(&b, 0),
                    .base = 1, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_VAR0,
                    .io_semantics.num_slots = 1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_fs(const struct depth_case *c)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "%s", c->name);
   nir_def *in = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                                .io_semantics.location = VARYING_SLOT_VAR0,
                                .io_semantics.num_slots = 1);

   if (c->memory) {
      b.shader->info.num_ssbos = 1;
      nir_store_ssbo(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 0x1, .align_mul = 4);
   }
   if (c->discard)
      nir_demote_if(&b, nir_flt_imm(&b, nir_channel(&b, in, 0), 0.5f));

   nir_store_output(&b, in, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);
   if (c->depth) {
      nir_store_output(&b, nir_channel(&b, in, 1), nir_imm_int(&b, 0),
                       .base = 1, .write_mask = 0x1,
                       .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DEPTH,
                       .io_semantics.num_slots = 1);
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   b.shader->info.fs.depth_layout = c->layout;
   b.shader->info.fs.early_fragment_tests = c->early;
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

/* The fragment record among the state the stream between start and end sets. */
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

static bool
run_case(struct pipe_context *pipe, const struct depth_case *c)
{
   struct pipe_shader_state vs_state = {.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_vs()};
   struct pipe_shader_state fs_state = {.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_fs(c)};
   void *vs = pipe->create_vs_state(pipe, &vs_state);
   void *fs = pipe->create_fs_state(pipe, &fs_state);
   CHECK(vs && fs);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   struct agx_context *ctx = agx_context(pipe);
   struct agx_batch *batch = agx_get_batch(ctx);
   const unsigned draws_before = batch->draws;
   const uint8_t *start = batch->vdm.current;
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &draw, 1);
   CHECK(ctx->batch == batch && batch->draws == draws_before + 1);

   uint32_t words[5];
   CHECK(find_fragment_record(batch, start, batch->vdm.current, words));
   const unsigned front = (words[2] >> 22) & 3, back = (words[3] >> 22) & 3;
   const unsigned expected =
      agx_chip_is_agx3d(agx_device(pipe->screen)->chip) ? c->mode_m6 : c->mode;
   const bool ok = front == expected && back == expected;
   printf("%s: %s, depth mode %u front, %u back, expected %u\n", c->name,
          ok ? "PASS" : "FAIL", front, back, expected);

   pipe->flush(pipe, NULL, 0);
   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_fs_state(pipe, fs);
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
   templ.format = PIPE_FORMAT_Z32_FLOAT;
   templ.bind = PIPE_BIND_DEPTH_STENCIL;
   struct pipe_resource *zs = screen->resource_create(screen, &templ);
   CHECK(rt && zs);

   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = PIPE_FORMAT_R8G8B8A8_UNORM},
      .zsbuf = {.texture = zs, .format = PIPE_FORMAT_Z32_FLOAT},
   };
   pipe->set_framebuffer_state(pipe, &fb);

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   struct pipe_rasterizer_state rast = {
      .depth_clip_near = 1,
      .depth_clip_far = 1,
      .front_ccw = 1,
      .flatshade_first = 1,
   };
   void *rast_so = pipe->create_rasterizer_state(pipe, &rast);
   struct pipe_blend_state blend = {.rt[0].colormask = PIPE_MASK_RGBA};
   void *blend_so = pipe->create_blend_state(pipe, &blend);
   struct pipe_depth_stencil_alpha_state dsa = {
      .depth_enabled = 1,
      .depth_writemask = 1,
      .depth_func = PIPE_FUNC_LESS,
   };
   void *dsa_so = pipe->create_depth_stencil_alpha_state(pipe, &dsa);
   void *ve = pipe->create_vertex_elements_state(pipe, 0, NULL);
   CHECK(rast_so && blend_so && dsa_so && ve);
   pipe->bind_rasterizer_state(pipe, rast_so);
   pipe->bind_blend_state(pipe, blend_so);
   pipe->bind_depth_stencil_alpha_state(pipe, dsa_so);
   pipe->bind_vertex_elements_state(pipe, ve);

   struct pipe_resource *buffer =
      pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                         64);
   CHECK(buffer);
   struct pipe_shader_buffer sb = {.buffer = buffer, .buffer_size = 64};
   pipe->set_shader_buffers(pipe, MESA_SHADER_FRAGMENT, 0, 1, &sb, 1);

   unsigned failed = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i)
      failed += !run_case(pipe, &cases[i]);

   pipe->set_shader_buffers(pipe, MESA_SHADER_FRAGMENT, 0, 1, NULL, 0);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->bind_blend_state(pipe, NULL);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, rast_so);
   pipe->delete_blend_state(pipe, blend_so);
   pipe->delete_depth_stencil_alpha_state(pipe, dsa_so);
   pipe->delete_vertex_elements_state(pipe, ve);
   pipe_resource_reference(&buffer, NULL);
   pipe_resource_reference(&zs, NULL);
   pipe_resource_reference(&rt, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   close(fd);
   return failed ? 1 : 0;
}
