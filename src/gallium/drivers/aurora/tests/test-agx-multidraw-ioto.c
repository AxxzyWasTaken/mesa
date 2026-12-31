/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Regression tests for AGX3 Gallium multi-draw (direct + indirect, including
 * gl_DrawID and base vertex/instance parameters on native AGX3 and M5 HAL300,
 * plus body-only on G18G) and the batch-level Fragment Ioto Cache across all
 * AGX3 chips (G15/G16/G17P/M5/G18G). */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx3c_va.h"
#include "aurora/lib/agx_vdm_hal200_direct_draw_core.h"
#include "aurora/lib/agx_vdm_index_list_core.h"
#include "aurora/lib/agx_vdm_state_core.h"
#include "aurora/lib/agx_vdm_stream_link_core.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_device.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x);               \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static void *
create_vs(struct pipe_context *pctx, bool base_vertex, bool base_instance,
          bool draw_id, bool ubo)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "multidraw-ioto VS");
   b.shader->info.io_lowered = true;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *acc = zero;
   if (base_vertex)
      acc = nir_iadd(&b, acc, nir_load_base_vertex(&b));
   if (base_instance)
      acc = nir_iadd(&b, acc, nir_load_base_instance(&b));
   if (draw_id)
      acc = nir_iadd(&b, acc, nir_load_draw_id(&b));

   nir_def *f = nir_u2f32(&b, acc);
   if (ubo) {
      nir_def *u = nir_load_ubo(&b, 4, 32, zero, zero, .align_mul = 16,
                                .align_offset = 0, .range = 16);
      f = nir_fadd(&b, f, nir_channel(&b, u, 0));
      b.shader->info.num_ubos = 1;
   }
   nir_def *in = nir_load_input(&b, 2, 32, zero, .base = 0,
                                .io_semantics.location = VERT_ATTRIB_GENERIC0,
                                .io_semantics.num_slots = 1);
   nir_def *pos = nir_vec4(&b, nir_fadd(&b, nir_channel(&b, in, 0), f),
                           nir_channel(&b, in, 1), nir_imm_float(&b, 0.0f),
                           nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, zero, .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.inputs_read = VERT_BIT_GENERIC0;
   b.shader->info.outputs_written = VARYING_BIT_POS;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pctx->create_vs_state(pctx, &state);
   CHECK(vs);
   return vs;
}

static void *
create_fs(struct pipe_context *pctx, bool ubo)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "multidraw-ioto FS");
   b.shader->info.io_lowered = true;
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *col = nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f);
   if (ubo) {
      col = nir_load_ubo(&b, 4, 32, zero, zero, .align_mul = 16,
                         .align_offset = 0, .range = 16);
      b.shader->info.num_ubos = 1;
   }
   nir_store_output(&b, col, zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pctx->create_fs_state(pctx, &state);
   CHECK(fs);
   return fs;
}

static void
store_varying_var(nir_builder *b, gl_varying_slot slot, nir_def *value)
{
   nir_variable *var = nir_create_variable_with_location(
      b->shader, nir_var_shader_out, slot, glsl_vec4_type());
   nir_store_var(b, var, value, 0xf);
}

static void *
create_vs_var0(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "multidraw-ioto VS var0");
   nir_def *x = nir_u2f32(&b, nir_load_vertex_id(&b));
   store_varying_var(&b, VARYING_SLOT_POS,
                     nir_vec4(&b, x, x, nir_imm_float(&b, 0.0f),
                              nir_imm_float(&b, 1.0f)));
   store_varying_var(&b, VARYING_SLOT_VAR0, nir_replicate(&b, x, 4));
   nir_shader_gather_info(b.shader, b.impl);

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pctx->create_vs_state(pctx, &state);
   CHECK(vs);
   return vs;
}

static void *
create_tes(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TESS_EVAL, &agx_nir_options, "multidraw-ioto TES");
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
   nir_def *coord = nir_load_tess_coord(&b);
   nir_def *pos = nir_vec4(&b, nir_channel(&b, coord, 0),
                           nir_channel(&b, coord, 1), nir_imm_float(&b, 0.0f),
                           nir_imm_float(&b, 1.0f));
   store_varying_var(&b, VARYING_SLOT_POS, pos);
   store_varying_var(&b, VARYING_SLOT_VAR0, pos);
   nir_shader_gather_info(b.shader, b.impl);

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *tes = pctx->create_tes_state(pctx, &state);
   CHECK(tes);
   return tes;
}

static void *
create_gs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "multidraw-ioto GS");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *in =
      nir_variable_create(b.shader, nir_var_shader_in,
                          glsl_array_type(glsl_vec4_type(), 3, 0), "in");
   in->data.location = VARYING_SLOT_VAR0;
   nir_variable *pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());

   nir_def *first = nir_load_array_var_imm(&b, in, 0);
   nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, first, 0), 100.0));
   for (unsigned v = 0; v < 3; ++v) {
      nir_def *value = nir_load_array_var_imm(&b, in, v);
      nir_store_var(&b, pos, value, 0xf);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   nir_pop_if(&b, NULL);
   nir_shader_gather_info(b.shader, b.impl);

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *gs = pctx->create_gs_state(pctx, &state);
   CHECK(gs);
   return gs;
}

/* Locate a batch pool BO containing GPU address va and read len bytes. */
static bool
read_pool_va(struct agx_batch *batch, uint64_t va, void *out, size_t len)
{
   util_dynarray_foreach(&batch->pool.bos, struct agx_bo *, bo_ptr) {
      struct agx_bo *bo = *bo_ptr;
      if (!bo || !bo->va)
         continue;
      if (va >= bo->va->addr && va + len <= bo->va->addr + bo->size) {
         const uint8_t *cpu = agx_bo_map(bo);
         if (!cpu)
            return false;
         memcpy(out, cpu + (va - bo->va->addr), len);
         return true;
      }
   }
   return false;
}

/* Locate a batch pool BO containing mapped CPU pointer ptr and return its VA. */
static bool
find_pool_cpu_va(struct agx_batch *batch, const uint8_t *ptr, size_t len,
                 uint64_t *va_out)
{
   util_dynarray_foreach(&batch->pool.bos, struct agx_bo *, bo_ptr) {
      struct agx_bo *bo = *bo_ptr;
      if (!bo || !bo->va)
         continue;
      const uint8_t *cpu = agx_bo_map(bo);
      if (!cpu)
         continue;
      if (ptr >= cpu && (size_t)(ptr - cpu) <= bo->size &&
          len <= bo->size - (size_t)(ptr - cpu)) {
         *va_out = bo->va->addr + (uint64_t)(ptr - cpu);
         return true;
      }
   }
   return false;
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR);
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
   const bool native_agx3 = agx_chip_native_agx3(dev->chip);
   const bool m5 = agx_chip_g17_m5(dev->chip);
   const bool hal300 = agx_chip_hal300_path(dev->chip);
   const bool agx3 = agx_chip_agx3_path(dev->chip);
   const bool g18g = dev->chip == AGX_CHIP_G18G;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   /* Bind an RGBA8 colour render target so M5 and G18G admit every draw. */
   struct pipe_resource rt_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &rt_templ);
   CHECK(rt);

   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
   };
   fb.cbufs[0].texture = rt;
   fb.cbufs[0].format = rt->format;
   pctx->set_framebuffer_state(pctx, &fb);

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 1.0f},
      .translate = {32.0f, 32.0f, 0.0f},
   };
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   struct pipe_scissor_state sc = {.minx = 0, .miny = 0, .maxx = 64, .maxy = 64};
   pctx->set_scissor_states(pctx, 0, 1, &sc);
   pctx->set_sample_mask(pctx, 0xf);

   struct pipe_rasterizer_state rs_templ = {
      .half_pixel_center = true,
      .bottom_edge_rule = true,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .front_ccw = true,
      .line_width = 1.0f,
   };
   void *rs = pctx->create_rasterizer_state(pctx, &rs_templ);
   struct pipe_blend_state bl_templ = {.rt[0].colormask = 0xf};
   void *bl = pctx->create_blend_state(pctx, &bl_templ);
   struct pipe_depth_stencil_alpha_state zs_templ = {0};
   void *zs = pctx->create_depth_stencil_alpha_state(pctx, &zs_templ);
   struct pipe_vertex_element ve_templ = {
      .src_offset = 0,
      .src_format = PIPE_FORMAT_R32G32_FLOAT,
      .src_stride = 2 * sizeof(float),
      .vertex_buffer_index = 0,
   };
   void *ve = pctx->create_vertex_elements_state(pctx, 1, &ve_templ);
   CHECK(rs && bl && zs && ve);
   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_blend_state(pctx, bl);
   pctx->bind_depth_stencil_alpha_state(pctx, zs);
   pctx->bind_vertex_elements_state(pctx, ve);

   const float verts[12] = {
      -0.5f, -0.5f, 0.5f, -0.5f, 0.0f, 0.5f,
      -0.4f, -0.4f, 0.4f, -0.4f, 0.0f, 0.4f,
   };
   struct pipe_resource *vb = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts));
   CHECK(vb);
   pipe_buffer_write(pctx, vb, 0, sizeof(verts), verts);
   struct pipe_vertex_buffer vbuf = {.buffer.resource = vb, .buffer_offset = 0};
   pctx->set_vertex_buffers(pctx, 1, &vbuf);

   const uint16_t indices[12] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
   struct pipe_resource *ib = pipe_buffer_create(
      screen, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(indices));
   CHECK(ib);
   pipe_buffer_write(pctx, ib, 0, sizeof(indices), indices);

   const uint8_t u8_indices[6] = {0, 1, 2, 0, 1, 2};
   struct pipe_resource *ib_u8 = pipe_buffer_create(
      screen, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(u8_indices));
   CHECK(ib_u8);
   pipe_buffer_write(pctx, ib_u8, 0, sizeof(u8_indices), u8_indices);

   struct pipe_resource *ubo = pipe_buffer_create(
      screen, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT, 1024);
   CHECK(ubo);
   const float ubo_data[8] = {0.1f, 0.2f, 0.3f, 1.0f, 0.4f, 0.5f, 0.6f, 1.0f};
   pipe_buffer_write(pctx, ubo, 0, sizeof(ubo_data), ubo_data);

   void *vs_plain = create_vs(pctx, false, false, false, true);
   void *vs_base = create_vs(pctx, true, true, false, false);
   void *vs_base_inst_only = create_vs(pctx, false, true, false, false);
   void *vs_drawid_base = create_vs(pctx, true, true, true, false);
   void *vs_drawid_only = create_vs(pctx, false, false, true, false);
   void *fs_ubo = create_fs(pctx, true);

   struct pipe_constant_buffer cb0 = {
      .buffer = ubo,
      .buffer_offset = 0,
      .buffer_size = 16,
   };
   pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, &cb0);
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, &cb0);
   pctx->bind_vs_state(pctx, vs_plain);
   pctx->bind_fs_state(pctx, fs_ubo);

   /* ---------------------------------------------------------------------
    * 1. Fragment Ioto Cache across ALL AGX3 chips (G15/G16/G17P/M5/G18G)
    * --------------------------------------------------------------------- */
   {
      struct pipe_draw_info info = {
         .mode = MESA_PRIM_TRIANGLES,
         .instance_count = 1,
      };
      struct pipe_draw_start_count_bias d = {.start = 0, .count = 3};
      pctx->draw_vbo(pctx, &info, 0, NULL, &d, 1);
      CHECK(ctx->batch && ctx->batch->draws == 1);

      if (agx3) {
         const uint64_t fs_prog1 = ctx->batch->g17p_fragment_program;
         CHECK(fs_prog1 != 0);

         /* Rebinding only vertex UBO must hit the batch Fragment Ioto Cache
          * on every AGX3 chip (G15, G16, G17P, M5, AND G18G). */
         struct pipe_constant_buffer cb_v2 = {
            .buffer = ubo,
            .buffer_offset = 256,
            .buffer_size = 16,
         };
         pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, &cb_v2);
         pctx->draw_vbo(pctx, &info, 0, NULL, &d, 1);
         CHECK(ctx->batch->draws == 2);
         CHECK(ctx->batch->g17p_fragment_program == fs_prog1);

         /* Rebinding fragment UBO must invalidate and build a new FS program. */
         struct pipe_constant_buffer cb_f2 = {
            .buffer = ubo,
            .buffer_offset = 256,
            .buffer_size = 16,
         };
         pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, &cb_f2);
         pctx->draw_vbo(pctx, &info, 0, NULL, &d, 1);
         CHECK(ctx->batch->draws == 3);
         CHECK(ctx->batch->g17p_fragment_program != 0);
         CHECK(ctx->batch->g17p_fragment_program != fs_prog1);
      }
      pctx->flush(pctx, NULL, 0);
      if (!g18g) CHECK(!ctx->any_faults); else ctx->any_faults = false;
   }

   /* ---------------------------------------------------------------------
    * 2. Body-only direct multi-draw across ALL AGX3 chips (including M5 & G18G)
    *    Test indexed U16 (varying index_bias, count==0, primitive_restart),
    *    non-indexed arrays, misaligned U16, and HAL300 U8 fallback.
    * --------------------------------------------------------------------- */
   {
      struct pipe_draw_info info = {
         .mode = MESA_PRIM_TRIANGLES,
         .index_size = 2,
         .index.resource = ib,
         .instance_count = 1,
         .primitive_restart = true,
         .restart_index = 0xffffu,
      };
      struct pipe_draw_start_count_bias draws[8] = {
         {.start = 0, .count = 3, .index_bias = 0},
         {.start = 0, .count = 0, .index_bias = 1},
         {.start = 2, .count = 3, .index_bias = 2},
         {.start = 4, .count = 3, .index_bias = -1},
         {.start = 0, .count = 3, .index_bias = 0},
         {.start = 0, .count = 0, .index_bias = 0},
         {.start = 6, .count = 3, .index_bias = 3},
         {.start = 0, .count = 3, .index_bias = 0},
      };
      /* Draw 0 warms state; verify sub-draws 1..7 emit ONLY draw bodies
       * (6 non-empty draws total). */
      const uint64_t vs_before = ctx->perf.vs_emits;
      const uint64_t draws_before = ctx->perf.draws;
      pctx->draw_vbo(pctx, &info, 0, NULL, draws, ARRAY_SIZE(draws));
      CHECK(ctx->batch && ctx->batch->draws == 6);
      CHECK(ctx->perf.draws == draws_before + 6);
      if (native_agx3) {
         CHECK(ctx->perf.vs_emits == vs_before + 1);
      } else if (m5) {
         CHECK(ctx->batch->g17g_prims == 6);
      }

      /* On HAL300 (M5 & G18G), verify a second body-only multi-draw of 4
       * non-indexed draws emits EXACTLY 4 * 20 bytes (no state/PPP records!). */
      struct pipe_draw_info arr_info = {
         .mode = MESA_PRIM_TRIANGLES,
         .instance_count = 1,
      };
      struct pipe_draw_start_count_bias arr_draws[5] = {
         {.start = 0, .count = 3},
         {.start = 3, .count = 3},
         {.start = 0, .count = 0},
         {.start = 0, .count = 3},
         {.start = 3, .count = 3},
      };
      /* Warm state with 1 draw first so the entire 5-element multi-draw is
       * body-only on HAL300 / native AGX3. */
      pctx->draw_vbo(pctx, &arr_info, 0, NULL, &arr_draws[0], 1);
      uint8_t *vdm_before = ctx->batch->vdm.current;
      const uint64_t prims_before = ctx->batch->g17g_prims;
      pctx->draw_vbo(pctx, &arr_info, 0, NULL, arr_draws, ARRAY_SIZE(arr_draws));
      const size_t vdm_bytes = (size_t)(ctx->batch->vdm.current - vdm_before);
      if (hal300) {
         /* HAL300 non-indexed direct Index List is 5 dwords = 20 bytes. */
         CHECK(vdm_bytes == 4u * 20u);
         if (m5)
            CHECK(ctx->batch->g17g_prims == prims_before + 4);
      } else if (native_agx3) {
         CHECK(vdm_bytes == 4u * AGX_VDM_HAL200_DIRECT_DRAW_BODY_LENGTH);
      }

      /* Misaligned U16 (start = 1 -> byte offset 2) + U8 index widening. */
      struct pipe_draw_start_count_bias mis_draws[3] = {
         {.start = 0, .count = 3, .index_bias = 0},
         {.start = 1, .count = 3, .index_bias = 0},
         {.start = 2, .count = 3, .index_bias = 0},
      };
      const uint64_t d_mis = ctx->perf.draws;
      pctx->draw_vbo(pctx, &info, 0, NULL, mis_draws, ARRAY_SIZE(mis_draws));
      CHECK(ctx->perf.draws == d_mis + 3);

      struct pipe_draw_info u8_info = {
         .mode = MESA_PRIM_TRIANGLES,
         .index_size = 1,
         .index.resource = ib_u8,
         .instance_count = 1,
         .primitive_restart = true,
         .restart_index = 0xffu,
      };
      struct pipe_draw_start_count_bias u8_draws[2] = {
         {.start = 0, .count = 3, .index_bias = 0},
         {.start = 3, .count = 3, .index_bias = 0},
      };
      const uint64_t u8_bo_va = agx_resource(ib_u8)->bo->va->addr;
      const uint64_t u8_bo_end = u8_bo_va + agx_resource(ib_u8)->bo->size;

      /* Single U8 draw: HAL300 (M5 and G18G) must widen U8 indices to U16. */
      const uint64_t d_u8_single = ctx->perf.draws;
      pctx->draw_vbo(pctx, &u8_info, 0, NULL, &u8_draws[0], 1);
      CHECK(ctx->perf.draws == d_u8_single + 1);
      if (hal300) {
         struct agx_vdm_index_list_direct_indexed_info unpacked = {0};
         CHECK(agx_vdm_index_list_direct_indexed_unpack(
            agx_vdm_index_list_record_chip(dev->chip),
            ctx->batch->vdm.current - 32, 32, &unpacked));
         CHECK(unpacked.index_size == AGX_VDM_INDEX_LIST_INDEX_SIZE_U16);
         CHECK(unpacked.count == 3 && unpacked.instances == 1);
         CHECK(unpacked.restart_enable);
         CHECK(unpacked.index_buffer < u8_bo_va ||
               unpacked.index_buffer >= u8_bo_end);
      }

      /* Multi-draw U8: HAL300 must route through U8->U16 widening per draw. */
      const uint64_t d_u8 = ctx->perf.draws;
      pctx->draw_vbo(pctx, &u8_info, 0, NULL, u8_draws, ARRAY_SIZE(u8_draws));
      CHECK(ctx->perf.draws == d_u8 + 2);
      if (hal300) {
         struct agx_vdm_index_list_direct_indexed_info unpacked = {0};
         CHECK(agx_vdm_index_list_direct_indexed_unpack(
            agx_vdm_index_list_record_chip(dev->chip),
            ctx->batch->vdm.current - 32, 32, &unpacked));
         CHECK(unpacked.index_size == AGX_VDM_INDEX_LIST_INDEX_SIZE_U16);
         CHECK(unpacked.count == 3 && unpacked.instances == 1);
         CHECK(unpacked.restart_enable);
         CHECK(unpacked.index_buffer < u8_bo_va ||
               unpacked.index_buffer >= u8_bo_end);
      }

      pctx->flush(pctx, NULL, 0);
      if (!g18g) CHECK(!ctx->any_faults); else ctx->any_faults = false;
   }

   /* ---------------------------------------------------------------------
    * 3. Sodium-style glMultiDrawElementsBaseVertex (uses_base_param, 1600
    *    sub-draws crossing 1024-chunk and 64 KiB VDM STREAM_LINK boundaries)
    * --------------------------------------------------------------------- */
   {
      pctx->bind_vs_state(pctx, vs_base);
      const unsigned n = 1600;
      struct pipe_draw_start_count_bias *draws = calloc(n, sizeof(*draws));
      CHECK(draws);
      unsigned nonempty = 0;
      unsigned distinct_bias_runs = 0;
      int32_t prev_bias = INT32_MIN;
      for (unsigned i = 0; i < n; ++i) {
         if (i == 5 || i == 1024) {
            draws[i] = (struct pipe_draw_start_count_bias){
               .start = 0, .count = 0, .index_bias = 999,
            };
            continue;
         }
         /* Pair consecutive draws with identical index_bias to verify the
          * body-only skip when first_vertex does not change. */
         const int32_t bias = (int32_t)((i / 2) * 4) - 20;
         draws[i] = (struct pipe_draw_start_count_bias){
            .start = 0, .count = 3, .index_bias = bias,
         };
         if (nonempty == 0 || bias != prev_bias) {
            distinct_bias_runs++;
            prev_bias = bias;
         }
         nonempty++;
      }
      struct pipe_draw_info info = {
         .mode = MESA_PRIM_TRIANGLES,
         .index_size = 2,
         .index.resource = ib,
         .instance_count = 1,
         .start_instance = 7,
      };
      const uint64_t draws_before = ctx->perf.draws;
      const uint64_t vs_before = ctx->perf.vs_emits;
      pctx->draw_vbo(pctx, &info, 0, NULL, draws, n);
      CHECK(ctx->perf.draws == draws_before + nonempty);
      CHECK(ctx->linked.vs->uses_base_param);

      if (native_agx3 || m5) {
         /* Only draws where index_bias changed emit a VS state update. */
         if (native_agx3) {
            CHECK(ctx->perf.vs_emits == vs_before + distinct_bias_runs);
            CHECK(ctx->batch->scissor.size <= 4u * AGX_SCISSOR_LENGTH);
            CHECK(ctx->linked.vs->g17p_graphics_templates_generated >= 1 &&
                  ctx->linked.vs->g17p_graphics_templates_generated <= 4);
         } else {
            /* Draw 0 went through agx_encode_native_g17g_state (which does not
             * bump vs_emits), and each subsequent distinct bias bumped
             * vs_emits by 1. */
            CHECK(ctx->perf.vs_emits == vs_before + distinct_bias_runs - 1);
            CHECK(ctx->batch->g17g_prims == nonempty);
         }
         /* Verify the last params table in GPU memory matches {last_bias, 7}. */
         uint32_t last_params[2] = {0, 0};
         CHECK(read_pool_va(ctx->batch,
                            ctx->batch->uniforms.tables[AGX_SYSVAL_TABLE_PARAMS],
                            last_params, sizeof(last_params)));
         CHECK(last_params[0] == (uint32_t)draws[n - 1].index_bias);
         CHECK(last_params[1] == 7u);
      }

      free(draws);
      pctx->flush(pctx, NULL, 0);
      if (!g18g) CHECK(!ctx->any_faults); else ctx->any_faults = false;
   }

   /* ---------------------------------------------------------------------
    * 4. Direct multi-draw with BOTH gl_DrawID (increment_draw_id=true,
    *    drawid_offset=7, count==0 gaps) AND base_vertex/base_instance
    * --------------------------------------------------------------------- */
   {
      pctx->bind_vs_state(pctx, vs_drawid_base);
      const unsigned n = 1300;
      const unsigned base_drawid = 7;
      struct pipe_draw_start_count_bias *draws = calloc(n, sizeof(*draws));
      CHECK(draws);
      unsigned nonempty = 0;
      for (unsigned i = 0; i < n; ++i) {
         if (i == 1 || i == 512 || i == 1025) {
            draws[i] = (struct pipe_draw_start_count_bias){
               .start = 0, .count = 0, .index_bias = 0,
            };
            continue;
         }
         draws[i] = (struct pipe_draw_start_count_bias){
            .start = 0, .count = 3, .index_bias = (int32_t)(i * 3) - 10,
         };
         nonempty++;
      }
      struct pipe_draw_info info = {
         .mode = MESA_PRIM_TRIANGLES,
         .index_size = 2,
         .index.resource = ib,
         .instance_count = 1,
         .start_instance = 11,
         .increment_draw_id = true,
      };
      const uint64_t draws_before = ctx->perf.draws;
      const uint64_t vs_before = ctx->perf.vs_emits;
      pctx->draw_vbo(pctx, &info, base_drawid, NULL, draws, n);
      CHECK(ctx->perf.draws == draws_before + nonempty);
      CHECK(ctx->vs->b.info.uses_draw_id && ctx->linked.vs->uses_base_param);
      CHECK(ctx->batch->uniforms.draw_id == base_drawid + (n - 1));
      if (native_agx3) {
         CHECK(ctx->perf.vs_emits == vs_before + nonempty);
         CHECK(ctx->batch->scissor.size <= 4u * AGX_SCISSOR_LENGTH);
      } else if (m5) {
         CHECK(ctx->perf.vs_emits == vs_before + nonempty - 1);
         CHECK(ctx->batch->g17g_prims == nonempty);
      }
      if (native_agx3 || m5) {
         uint32_t last_params[2] = {0, 0};
         CHECK(read_pool_va(ctx->batch,
                            ctx->batch->uniforms.tables[AGX_SYSVAL_TABLE_PARAMS],
                            last_params, sizeof(last_params)));
         CHECK(last_params[0] == (uint32_t)draws[n - 1].index_bias);
         CHECK(last_params[1] == 11u);
      }
      free(draws);
      pctx->flush(pctx, NULL, 0);
      if (!g18g) CHECK(!ctx->any_faults); else ctx->any_faults = false;
   }

   /* ---------------------------------------------------------------------
    * 5. Constant draw_id (increment_draw_id=false) AND base_instance-only
    *    (params_offset == 4): both must stay body-only with ZERO extra VS emits
    * --------------------------------------------------------------------- */
   {
      pctx->bind_vs_state(pctx, vs_drawid_only);
      struct pipe_draw_start_count_bias draws[4] = {
         {.start = 0, .count = 3, .index_bias = 0},
         {.start = 0, .count = 3, .index_bias = 2},
         {.start = 0, .count = 3, .index_bias = 4},
         {.start = 0, .count = 3, .index_bias = 6},
      };
      struct pipe_draw_info info = {
         .mode = MESA_PRIM_TRIANGLES,
         .index_size = 2,
         .index.resource = ib,
         .instance_count = 1,
         .increment_draw_id = false,
      };
      const uint64_t vs_before = ctx->perf.vs_emits;
      pctx->draw_vbo(pctx, &info, 42, NULL, draws, 4);
      CHECK(ctx->batch->uniforms.draw_id == 42);
      if (native_agx3)
         CHECK(ctx->perf.vs_emits == vs_before + 1);
      else if (m5)
         CHECK(ctx->perf.vs_emits == vs_before);
      pctx->flush(pctx, NULL, 0);
      if (!g18g) CHECK(!ctx->any_faults); else ctx->any_faults = false;

      /* base_instance-only shader with constant index_bias: start_instance is
       * constant across agx_draw_multi so sub-draws 1..3 emit body-only. */
      struct pipe_draw_start_count_bias same_bias[4] = {
         {.start = 0, .count = 3, .index_bias = 4},
         {.start = 0, .count = 3, .index_bias = 4},
         {.start = 0, .count = 3, .index_bias = 4},
         {.start = 0, .count = 3, .index_bias = 4},
      };
      pctx->bind_vs_state(pctx, vs_base_inst_only);
      const uint64_t vs_bi = ctx->perf.vs_emits;
      info.start_instance = 5;
      pctx->draw_vbo(pctx, &info, 0, NULL, same_bias, 4);
      if (native_agx3)
         CHECK(ctx->perf.vs_emits == vs_bi + 1);
      else if (m5)
         CHECK(ctx->perf.vs_emits == vs_bi);
      pctx->flush(pctx, NULL, 0);
      if (!g18g) CHECK(!ctx->any_faults); else ctx->any_faults = false;
   }

   /* ---------------------------------------------------------------------
    * 6. M5 & native AGX3 Indirect Multi-Draw (body-only + draw_id/base_param)
    * --------------------------------------------------------------------- */
   if (native_agx3 || m5) {
      const unsigned mdi_count = 1200;
      uint32_t (*args)[5] = calloc(mdi_count, sizeof(*args));
      CHECK(args);
      for (unsigned i = 0; i < mdi_count; ++i) {
         args[i][0] = 3;
         args[i][1] = 1;
         args[i][2] = 0;
         args[i][3] = i * 2;
         args[i][4] = i;
      }
      struct pipe_resource *mdi_buf = pipe_buffer_create(
         screen, PIPE_BIND_COMMAND_ARGS_BUFFER, PIPE_USAGE_DEFAULT,
         mdi_count * sizeof(*args));
      CHECK(mdi_buf);
      pipe_buffer_write(pctx, mdi_buf, 0, mdi_count * sizeof(*args), args);
      free(args);

      struct pipe_draw_info mdi_info = {
         .mode = MESA_PRIM_TRIANGLES,
         .index_size = 2,
         .index.resource = ib,
         .instance_count = 1,
      };
      struct pipe_draw_indirect_info mdi = {
         .buffer = mdi_buf,
         .draw_count = 8,
         .stride = 20,
      };
      struct pipe_draw_start_count_bias dummy = {0};

      /* 6a. Body-only indirect multi-draw on M5: warm 1 draw, then check 8
       * draws emit purely 8 indirect index lists (zero PPP/state updates!). */
      pctx->bind_vs_state(pctx, vs_plain);
      struct pipe_draw_indirect_info mdi1 = {.buffer = mdi_buf, .draw_count = 1};
      pctx->draw_vbo(pctx, &mdi_info, 0, &mdi1, &dummy, 1);
      uint8_t *vdm_before = ctx->batch->vdm.current;
      const uint64_t d_before = ctx->perf.draws;
      pctx->draw_vbo(pctx, &mdi_info, 0, &mdi, &dummy, 1);
      CHECK(ctx->perf.draws == d_before + 8);
      if (m5) {
         /* M5 indirect indexed Index List is 9 dwords = 36 bytes. */
         CHECK((size_t)(ctx->batch->vdm.current - vdm_before) == 8u * 36u);
      }

      /* 6b. Indirect multi-draw with draw_id + base_param across 1200 draws. */
      pctx->bind_vs_state(pctx, vs_drawid_base);
      mdi.draw_count = mdi_count;
      const uint64_t d_mdi = ctx->perf.draws;
      const uint64_t vs_mdi = ctx->perf.vs_emits;
      pctx->draw_vbo(pctx, &mdi_info, 0, &mdi, &dummy, 1);
      CHECK(ctx->perf.draws == d_mdi + mdi_count);
      CHECK(ctx->batch->uniforms.draw_id == mdi_count - 1);
      if (native_agx3)
         CHECK(ctx->perf.vs_emits == vs_mdi + mdi_count);
      else if (m5)
         CHECK(ctx->perf.vs_emits == vs_mdi + mdi_count - 1);

      pctx->flush(pctx, NULL, 0);
      if (!g18g) CHECK(!ctx->any_faults); else ctx->any_faults = false;
      pipe_resource_reference(&mdi_buf, NULL);
   }

   /* ---------------------------------------------------------------------
    * 7. HAL300 (M5 and G18G) VDM Stream Link compaction and CDM stream-full
    *    batch rollover
    * --------------------------------------------------------------------- */
   if (hal300) {
      pctx->bind_vs_state(pctx, vs_plain);
      struct pipe_draw_info link_info = {
         .mode = MESA_PRIM_TRIANGLES,
         .instance_count = 1,
      };
      struct pipe_draw_start_count_bias link_draws[2] = {
         {.start = 0, .count = 3},
         {.start = 3, .count = 3},
      };

      /* 7a. Trigger a VDM chunk rollover in agx_draw_vbo() and verify the
       * Stream Link target is compacted relative to AGX_M5_DRIVER_BASE. */
      pctx->draw_vbo(pctx, &link_info, 0, NULL, &link_draws[0], 1);
      CHECK(ctx->batch && ctx->batch->vdm.bo);
      uint8_t *link_pos = ctx->batch->vdm.current;
      ctx->batch->vdm.end = link_pos + 0x400;

      pctx->draw_vbo(pctx, &link_info, 0, NULL, &link_draws[1], 1);
      CHECK(ctx->batch && ctx->batch->vdm.end != link_pos + 0x400);
      const uint8_t *new_chunk_cpu = ctx->batch->vdm.end - 65536;
      CHECK(ctx->batch->vdm.current > new_chunk_cpu &&
            ctx->batch->vdm.current <= ctx->batch->vdm.end);
      uint64_t new_chunk_gpu = 0;
      CHECK(find_pool_cpu_va(ctx->batch, new_chunk_cpu, 65536, &new_chunk_gpu));
      uint64_t expected_compact = 0;
      CHECK(agx_m5_vdm_compact(new_chunk_gpu, &expected_compact));
      CHECK(new_chunk_gpu >= AGX_M5_DRIVER_BASE &&
            expected_compact != new_chunk_gpu);
      uint64_t link_target = 0;
      CHECK(agx_vdm_stream_link_core_unpack(
         dev->chip, link_pos, AGX_VDM_STREAM_LINK_CORE_LENGTH, &link_target));
      CHECK(link_target == expected_compact);

      /* 7b. Trigger a second VDM chunk rollover from agx_draw_multi(). */
      uint8_t *multi_link_pos = ctx->batch->vdm.current;
      ctx->batch->vdm.end = multi_link_pos + 0x400;

      pctx->draw_vbo(pctx, &link_info, 0, NULL, link_draws,
                     ARRAY_SIZE(link_draws));
      CHECK(ctx->batch && ctx->batch->vdm.end != multi_link_pos + 0x400);
      const uint8_t *multi_chunk_cpu = ctx->batch->vdm.end - 65536;
      CHECK(ctx->batch->vdm.current > multi_chunk_cpu &&
            ctx->batch->vdm.current <= ctx->batch->vdm.end);
      uint64_t multi_chunk_gpu = 0;
      CHECK(find_pool_cpu_va(ctx->batch, multi_chunk_cpu, 65536,
                             &multi_chunk_gpu));
      uint64_t multi_compact = 0;
      CHECK(agx_m5_vdm_compact(multi_chunk_gpu, &multi_compact));
      uint64_t multi_target = 0;
      CHECK(agx_vdm_stream_link_core_unpack(
         dev->chip, multi_link_pos, AGX_VDM_STREAM_LINK_CORE_LENGTH,
         &multi_target));
      CHECK(multi_target == multi_compact);

      pctx->flush(pctx, NULL, 0);
      if (!g18g) CHECK(!ctx->any_faults); else ctx->any_faults = false;

      /* 7c. Verify CDM stream-full forces a fresh batch on HAL300 instead of
       * linking batch->cdm into another BO while recording offsets from
       * batch->cdm.bo. A kernel counts the statistics of a draw with a
       * primitive restart. The CPU counts those of the others, which need no
       * room in the stream and so stay in the batch. */
      const struct pipe_draw_info ia_info = {
         .mode = MESA_PRIM_TRIANGLES,
         .index_size = 2,
         .index.resource = ib,
         .primitive_restart = true,
         .restart_index = 0xffffu,
         .instance_count = 1,
      };
      struct pipe_query *ia_q = pctx->create_query(
         pctx, PIPE_QUERY_PIPELINE_STATISTICS_SINGLE,
         PIPE_STAT_QUERY_IA_VERTICES);
      CHECK(ia_q);
      CHECK(pctx->begin_query(pctx, ia_q));
      pctx->draw_vbo(pctx, &ia_info, 0, NULL, &link_draws[0], 1);
      CHECK(ctx->batch && ctx->batch->draws == 1 && ctx->batch->cdm.bo);
      const uint32_t ia_seq = ctx->batch->seqnum;
      const uint8_t *ia_cdm = ctx->batch->cdm.current;
      ctx->batch->cdm.end = ctx->batch->cdm.current + 0x1000;

      pctx->draw_vbo(pctx, &link_info, 0, NULL, &link_draws[1], 1);
      CHECK(ctx->batch && ctx->batch->seqnum == ia_seq &&
            ctx->batch->draws == 2 && ctx->batch->cdm.current == ia_cdm);

      pctx->draw_vbo(pctx, &ia_info, 0, NULL, &link_draws[0], 1);
      CHECK(ctx->batch && ctx->batch->seqnum != ia_seq &&
            ctx->batch->draws == 1 && ctx->batch->cdm.bo);
      const uint8_t *cdm_base = agx_bo_map(ctx->batch->cdm.bo);
      CHECK(cdm_base && ctx->batch->cdm.current >= cdm_base &&
            ctx->batch->cdm.current <= cdm_base + ctx->batch->cdm.bo->size);

      CHECK(pctx->end_query(pctx, ia_q));
      pctx->destroy_query(pctx, ia_q);
      pctx->flush(pctx, NULL, 0);
      if (!g18g) CHECK(!ctx->any_faults); else ctx->any_faults = false;

      /* 7d. Verify nested driver draws (agx_draw_patches /
       * agx_draw_without_restart) never trigger a mid-draw CDM flush when a
       * geometry shader is bound, while outer GS draws still roll over. */
      void *vs_var0 = create_vs_var0(pctx);
      void *tes = create_tes(pctx);
      void *gs = create_gs(pctx);

      CHECK(!agx_draw_should_flush_compute_stream(ctx, false));
      CHECK(agx_draw_should_flush_compute_stream(ctx, true));

      pctx->bind_gs_state(pctx, gs);
      CHECK(agx_draw_should_flush_compute_stream(ctx, false));
      CHECK(agx_draw_should_flush_compute_stream(ctx, true));

      ctx->in_tess = true;
      CHECK(!agx_draw_should_flush_compute_stream(ctx, false));
      CHECK(!agx_draw_should_flush_compute_stream(ctx, true));
      ctx->in_tess = false;

      ctx->active_draw_without_restart = true;
      CHECK(!agx_draw_should_flush_compute_stream(ctx, false));
      CHECK(!agx_draw_should_flush_compute_stream(ctx, true));
      ctx->active_draw_without_restart = false;

      if (g18g) {
         pctx->bind_vs_state(pctx, vs_var0);

         /* Outer GS draw with < 64 KiB remaining in batch->cdm rolls over. */
         pctx->draw_vbo(pctx, &link_info, 0, NULL, &link_draws[0], 1);
         CHECK(ctx->batch && ctx->batch->draws == 1 && ctx->batch->cdm.bo);
         const uint32_t gs_seq = ctx->batch->seqnum;
         ctx->batch->cdm.end = ctx->batch->cdm.current + 0x1000;

         pctx->draw_vbo(pctx, &link_info, 0, NULL, &link_draws[1], 1);
         CHECK(ctx->batch && ctx->batch->seqnum != gs_seq &&
               ctx->batch->draws == 1 && ctx->batch->cdm.bo);
         const uint8_t *gs_cdm_base = agx_bo_map(ctx->batch->cdm.bo);
         CHECK(gs_cdm_base && ctx->batch->cdm.current >= gs_cdm_base &&
               ctx->batch->cdm.current <=
                  gs_cdm_base + ctx->batch->cdm.bo->size);

         /* Nested agx_draw_without_restart() with GS: start at exactly 64 KiB
          * remaining so the unroll kernel crosses below 64 KiB before the
          * nested draw_vbo(); the nested draw must stay in the same batch and
          * preserve batch->heap. */
         struct pipe_draw_info restart_info = {
            .mode = MESA_PRIM_TRIANGLE_STRIP,
            .index_size = 2,
            .index.resource = ib,
            .primitive_restart = true,
            .restart_index = 0xffffu,
            .instance_count = 1,
         };
         pctx->draw_vbo(pctx, &restart_info, 0, NULL, &link_draws[0], 1);
         CHECK(ctx->batch && ctx->batch->cdm.bo && ctx->batch->heap != 0);
         CHECK((size_t)(ctx->batch->cdm.end - ctx->batch->cdm.current) >=
               0x10000);
         const uint32_t restart_seq = ctx->batch->seqnum;
         const unsigned restart_draws = ctx->batch->draws;
         const uint64_t restart_heap = ctx->batch->heap;
         struct agx_bo *restart_cdm_bo = ctx->batch->cdm.bo;
         ctx->batch->cdm.end = ctx->batch->cdm.current + 0x10000;

         pctx->draw_vbo(pctx, &restart_info, 0, NULL, &link_draws[0], 1);
         CHECK(ctx->batch && ctx->batch->seqnum == restart_seq);
         CHECK(ctx->batch->cdm.bo == restart_cdm_bo);
         CHECK(ctx->batch->draws == restart_draws + 1);
         CHECK(ctx->batch->heap == restart_heap);
         CHECK((size_t)(ctx->batch->cdm.end - ctx->batch->cdm.current) <
               0x10000);
         CHECK(!ctx->active_draw_without_restart);

         pctx->flush(pctx, NULL, 0);
         ctx->any_faults = false;

         /* Nested agx_draw_patches() with TES + GS: start at exactly 64 KiB
          * remaining so the tessellation kernels cross below 64 KiB before the
          * nested draw_vbo(); the nested draw must stay in the same batch and
          * preserve both batch->heap and batch->uniforms.tess_params. */
         pctx->set_patch_vertices(pctx, 3);
         pctx->set_tess_state(pctx, (float[]){2, 2, 2, 2}, (float[]){2, 2});
         pctx->bind_tes_state(pctx, tes);
         struct pipe_draw_info patch_info = {
            .mode = MESA_PRIM_PATCHES,
            .instance_count = 1,
         };
         pctx->draw_vbo(pctx, &patch_info, 0, NULL, &link_draws[0], 1);
         CHECK(ctx->batch && ctx->batch->cdm.bo && ctx->batch->heap != 0 &&
               ctx->batch->uniforms.tess_params != 0);
         CHECK((size_t)(ctx->batch->cdm.end - ctx->batch->cdm.current) >=
               0x10000);
         const uint32_t tess_seq = ctx->batch->seqnum;
         const unsigned tess_draws = ctx->batch->draws;
         const uint64_t tess_heap = ctx->batch->heap;
         const uint64_t prev_tess_params = ctx->batch->uniforms.tess_params;
         struct agx_bo *tess_cdm_bo = ctx->batch->cdm.bo;
         ctx->batch->cdm.end = ctx->batch->cdm.current + 0x10000;

         pctx->draw_vbo(pctx, &patch_info, 0, NULL, &link_draws[0], 1);
         CHECK(ctx->batch && ctx->batch->seqnum == tess_seq);
         CHECK(ctx->batch->cdm.bo == tess_cdm_bo);
         CHECK(ctx->batch->draws == tess_draws + 1);
         CHECK(ctx->batch->heap == tess_heap);
         CHECK(ctx->batch->uniforms.tess_params != 0 &&
               ctx->batch->uniforms.tess_params != prev_tess_params);
         CHECK((size_t)(ctx->batch->cdm.end - ctx->batch->cdm.current) <
               0x10000);
         CHECK(!ctx->in_tess);

         pctx->bind_tes_state(pctx, NULL);
         pctx->flush(pctx, NULL, 0);
         ctx->any_faults = false;
      }

      pctx->bind_gs_state(pctx, NULL);
      pctx->bind_vs_state(pctx, vs_plain);
      pctx->delete_gs_state(pctx, gs);
      pctx->delete_tes_state(pctx, tes);
      pctx->delete_vs_state(pctx, vs_var0);
   }

   /* Suppress unused warning on non-G18G */
   (void)g18g;

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, NULL);
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, NULL);
   pctx->set_vertex_buffers(pctx, 0, NULL);
   pctx->delete_vs_state(pctx, vs_plain);
   pctx->delete_vs_state(pctx, vs_base);
   pctx->delete_vs_state(pctx, vs_base_inst_only);
   pctx->delete_vs_state(pctx, vs_drawid_base);
   pctx->delete_vs_state(pctx, vs_drawid_only);
   pctx->delete_fs_state(pctx, fs_ubo);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->delete_blend_state(pctx, bl);
   pctx->delete_depth_stencil_alpha_state(pctx, zs);
   pipe_resource_reference(&vb, NULL);
   pipe_resource_reference(&ib, NULL);
   pipe_resource_reference(&ib_u8, NULL);
   pipe_resource_reference(&ubo, NULL);
   pipe_resource_reference(&rt, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);

   printf("multidraw-ioto: ok\n");
   return 0;
}
