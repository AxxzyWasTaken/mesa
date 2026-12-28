/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Stress concurrent multi-context use of shared Gallium shader CSOs
 * (pipe_caps.shareable_shaders = true) across AGX2, native AGX3, M5, and G18G:
 *  - concurrent graphics draws sharing VS/FS CSOs across varying RT formats,
 *    blend states, vertex strides, and UBO bindings (so->variants,
 *    so->linked_shaders, linked->g17p_graphics_templates /
 *    linked->m5_graphics_templates MRU splicing + eviction, agx_draw_vbo_repeat)
 *  - concurrent compute dispatches and get_compute_state_info() sharing a CS
 *    CSO across varying UBO/SSBO buffers (so->cached_cs, so->variants,
 *    cs->agx3_compute_bo, cs->g17p_compute_templates MRU + eviction)
 *  - concurrent lazy helper CSO creation on shared shaders (corner_progs and
 *    passthrough_tcs[])
 *  - cross-context M5 CPU XFB (agx_xfb_cpu) and swtnl (agx_swtnl) draw-shader
 *    lifetimes: create and draw on ctx1, destroy ctx1, then draw concurrently
 *    on ctx2 and ctx3 with the surviving shared shaders and verify XFB capture
 */
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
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
         abort();                                                              \
      }                                                                        \
   } while (0)

#define NUM_WORKERS 4
#define NUM_UBOS    12

static void *
create_gfx_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "shared_gfx_vs");
   b.shader->info.io_lowered = true;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *off = nir_load_ubo(&b, 4, 32, zero, zero, .align_mul = 16,
                               .align_offset = 0, .range = 16);
   nir_def *in = nir_load_input(&b, 2, 32, zero, .base = 0,
                                .io_semantics.location = VERT_ATTRIB_GENERIC0,
                                .io_semantics.num_slots = 1);
   nir_def *pos = nir_vec4(
      &b, nir_fadd(&b, nir_channel(&b, off, 0), nir_channel(&b, in, 0)),
      nir_fadd(&b, nir_channel(&b, off, 1), nir_channel(&b, in, 1)),
      nir_channel(&b, off, 2), nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, zero, .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.inputs_read = VERT_BIT_GENERIC0;
   b.shader->info.outputs_written = VARYING_BIT_POS;
   b.shader->info.num_ubos = 1;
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
create_gfx_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "shared_gfx_fs");
   b.shader->info.io_lowered = true;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *col = nir_load_ubo(&b, 4, 32, zero, zero, .align_mul = 16,
                               .align_offset = 0, .range = 16);
   nir_store_output(&b, col, zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   b.shader->info.num_ubos = 1;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pctx->create_fs_state(pctx, &state);
   CHECK(fs);
   return fs;
}

static void *
create_shared_cs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shared_cs");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ubos = 1;
   b.shader->info.num_ssbos = 1;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *bias = nir_load_ubo(&b, 1, 32, zero, zero, .align_mul = 4,
                                .range = 16);
   nir_def *val = nir_fadd(&b, nir_u2f32(&b, gid), bias);
   nir_store_ssbo(&b, val, zero, nir_ishl_imm(&b, gid, 2), .write_mask = 1,
                  .align_mul = 4);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_compute_state state = {
      .ir_type = PIPE_SHADER_IR_NIR,
      .prog = b.shader,
   };
   void *cs = pctx->create_compute_state(pctx, &state);
   CHECK(cs);
   return cs;
}

static void *
create_point_size_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "shared_corner_vs");

   nir_variable *out_pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_variable *out_psiz = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_PSIZ, glsl_float_type());

   nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_def *x = nir_fadd_imm(&b, nir_fmul_imm(&b, vid, 0.25f), -0.5f);
   nir_store_var(&b, out_pos,
                 nir_vec4(&b, x, nir_imm_float(&b, 0.25f),
                          nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_store_var(&b, out_psiz, nir_fadd_imm(&b, vid, 2.0f), 0x1);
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
create_simple_tes(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TESS_EVAL, &agx_nir_options, "shared_tes");
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;

   nir_variable *out_pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_def *tc = nir_load_tess_coord(&b);
   nir_store_var(&b, out_pos,
                 nir_vec4(&b, nir_channel(&b, tc, 0), nir_channel(&b, tc, 1),
                          nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *tes = pctx->create_tes_state(pctx, &state);
   CHECK(tes);
   return tes;
}

static void *
create_const_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "shared_const_fs");
   b.shader->info.io_lowered = true;
   nir_store_output(&b, nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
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

static struct pipe_resource *
create_rt(struct pipe_screen *screen, enum pipe_format format, unsigned layers)
{
   struct pipe_resource templ = {
      .target = layers > 1 ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D,
      .format = format,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = layers,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *tex = screen->resource_create(screen, &templ);
   CHECK(tex);
   return tex;
}

struct gfx_worker_args {
   struct pipe_screen *screen;
   pthread_barrier_t *barrier;
   void *vs;
   void *fs;
   unsigned tid;
};

static void *
gfx_worker(void *arg)
{
   struct gfx_worker_args *a = arg;
   struct pipe_context *pctx = a->screen->context_create(a->screen, NULL, 0);
   CHECK(pctx);

   static const enum pipe_format fmts[3] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_B8G8R8A8_UNORM,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
   };

   struct pipe_resource *rts[3];
   for (unsigned i = 0; i < 3; ++i)
      rts[i] = create_rt(a->screen, fmts[i], 1);

   const float verts[6] = {
      -0.5f, -0.5f,
       0.5f, -0.5f,
       0.0f,  0.5f,
   };
   struct pipe_resource *vbo = pipe_buffer_create_with_data(
      pctx, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts), verts);
   CHECK(vbo);

   /* Distinct UBO buffers force multiple template shapes/evictions (> 8)
    * across threads sharing the same linked VS and FS. */
   struct pipe_resource *ubos[NUM_UBOS];
   for (unsigned i = 0; i < NUM_UBOS; ++i) {
      const float data[4] = {0.01f * (i + a->tid), 0.02f * i, 0.0f, 1.0f};
      ubos[i] = pipe_buffer_create_with_data(
         pctx, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT, sizeof(data),
         data);
      CHECK(ubos[i]);
   }

   struct pipe_rasterizer_state rs_tmpl = {
      .half_pixel_center = true,
      .bottom_edge_rule = true,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .front_ccw = true,
      .line_width = 1.0f,
      .point_size = 1.0f,
   };
   void *rs = pctx->create_rasterizer_state(pctx, &rs_tmpl);
   CHECK(rs);

   struct pipe_depth_stencil_alpha_state zsa_tmpl = {0};
   void *zsa = pctx->create_depth_stencil_alpha_state(pctx, &zsa_tmpl);
   CHECK(zsa);

   void *blends[2];
   for (unsigned b = 0; b < 2; ++b) {
      struct pipe_blend_state bt = {0};
      bt.rt[0].colormask = PIPE_MASK_RGBA;
      if (b) {
         bt.rt[0].blend_enable = 1;
         bt.rt[0].rgb_func = PIPE_BLEND_ADD;
         bt.rt[0].rgb_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
         bt.rt[0].rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
         bt.rt[0].alpha_func = PIPE_BLEND_ADD;
         bt.rt[0].alpha_src_factor = PIPE_BLENDFACTOR_ONE;
         bt.rt[0].alpha_dst_factor = PIPE_BLENDFACTOR_ZERO;
      }
      blends[b] = pctx->create_blend_state(pctx, &bt);
      CHECK(blends[b]);
   }

   void *velems[2];
   for (unsigned v = 0; v < 2; ++v) {
      struct pipe_vertex_element ve = {
         .src_offset = 0,
         .src_format = PIPE_FORMAT_R32G32_FLOAT,
         .src_stride = v ? 12 : 8,
         .vertex_buffer_index = 0,
      };
      velems[v] = pctx->create_vertex_elements_state(pctx, 1, &ve);
      CHECK(velems[v]);
   }

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   struct pipe_scissor_state sc = {.minx = 0, .miny = 0, .maxx = 64, .maxy = 64};

   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_scissor_states(pctx, 0, 1, &sc);

   struct pipe_vertex_buffer vb = {.buffer.resource = vbo};
   pctx->set_vertex_buffers(pctx, 1, &vb);
   pctx->bind_vs_state(pctx, a->vs);
   pctx->bind_fs_state(pctx, a->fs);

   pthread_barrier_wait(a->barrier);

   for (unsigned iter = 0; iter < 64; ++iter) {
      const unsigned rt_idx = (iter / 8 + a->tid) % 3;
      struct pipe_framebuffer_state fb = {
         .width = 64,
         .height = 64,
         .nr_cbufs = 1,
      };
      fb.cbufs[0].texture = rts[rt_idx];
      fb.cbufs[0].format = fmts[rt_idx];
      pctx->set_framebuffer_state(pctx, &fb);
      pctx->bind_blend_state(pctx, blends[(iter / 16 + a->tid) & 1]);
      pctx->bind_vertex_elements_state(pctx, velems[(iter / 32 + a->tid) & 1]);

      const unsigned ubo_idx = (iter + a->tid * 3) % NUM_UBOS;
      struct pipe_constant_buffer cb = {
         .buffer = ubos[ubo_idx],
         .buffer_size = 16,
      };
      pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, &cb);
      pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, &cb);

      struct pipe_draw_info info = {
         .mode = MESA_PRIM_TRIANGLES,
         .instance_count = 1,
      };
      struct pipe_draw_start_count_bias draw = {.start = 0, .count = 3};
      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);

      /* Issue a second draw with only the VS UBO changed to hit
       * agx_draw_vbo_repeat() concurrently with template evictions. */
      cb.buffer = ubos[(ubo_idx + 1) % NUM_UBOS];
      pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, &cb);
      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
   }

   pctx->flush(pctx, NULL, 0);
   CHECK(agx_context(pctx)->skipped_no_program == 0);

   struct pipe_framebuffer_state empty = {0};
   pctx->set_framebuffer_state(pctx, &empty);
   pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, NULL);
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, NULL);
   pctx->set_vertex_buffers(pctx, 0, NULL);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_blend_state(pctx, blends[0]);
   pctx->delete_blend_state(pctx, blends[1]);
   pctx->delete_vertex_elements_state(pctx, velems[0]);
   pctx->delete_vertex_elements_state(pctx, velems[1]);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   for (unsigned i = 0; i < NUM_UBOS; ++i)
      pipe_resource_reference(&ubos[i], NULL);
   pipe_resource_reference(&vbo, NULL);
   for (unsigned i = 0; i < 3; ++i)
      pipe_resource_reference(&rts[i], NULL);
   pctx->destroy(pctx);
   return NULL;
}

static void
test_concurrent_graphics_sharing(struct pipe_screen *screen)
{
   struct pipe_context *creator = screen->context_create(screen, NULL, 0);
   CHECK(creator);

   void *vs = create_gfx_vs(creator);
   void *fs = create_gfx_fs(creator);

   pthread_barrier_t barrier;
   CHECK(pthread_barrier_init(&barrier, NULL, NUM_WORKERS) == 0);

   pthread_t threads[NUM_WORKERS];
   struct gfx_worker_args args[NUM_WORKERS];
   for (unsigned i = 0; i < NUM_WORKERS; ++i) {
      args[i] = (struct gfx_worker_args){
         .screen = screen,
         .barrier = &barrier,
         .vs = vs,
         .fs = fs,
         .tid = i,
      };
      CHECK(pthread_create(&threads[i], NULL, gfx_worker, &args[i]) == 0);
   }

   for (unsigned i = 0; i < NUM_WORKERS; ++i)
      CHECK(pthread_join(threads[i], NULL) == 0);

   pthread_barrier_destroy(&barrier);

   creator->delete_vs_state(creator, vs);
   creator->delete_fs_state(creator, fs);
   creator->destroy(creator);
}

struct cs_worker_args {
   struct pipe_screen *screen;
   pthread_barrier_t *barrier;
   void *cs;
   unsigned tid;
};

static void *
cs_worker(void *arg)
{
   struct cs_worker_args *a = arg;
   struct pipe_context *pctx = a->screen->context_create(a->screen, NULL, 0);
   CHECK(pctx);

   struct pipe_resource *ubos[NUM_UBOS];
   struct pipe_resource *ssbos[NUM_UBOS];
   for (unsigned i = 0; i < NUM_UBOS; ++i) {
      const float bias = (float)(i + a->tid);
      ubos[i] = pipe_buffer_create_with_data(
         pctx, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT, sizeof(bias),
         &bias);
      CHECK(ubos[i]);
      ssbos[i] = pipe_buffer_create(a->screen, PIPE_BIND_SHADER_BUFFER,
                                    PIPE_USAGE_DEFAULT, 256);
      CHECK(ssbos[i]);
   }

   pctx->bind_compute_state(pctx, a->cs);

   pthread_barrier_wait(a->barrier);

   struct pipe_compute_state_object_info cs_info = {0};
   pctx->get_compute_state_info(pctx, a->cs, &cs_info);
   CHECK(cs_info.preferred_simd_size == 32 && cs_info.max_threads > 0);

   const struct pipe_grid_info grid = {
      .block = {32, 1, 1},
      .grid = {2, 1, 1},
   };
   for (unsigned iter = 0; iter < 64; ++iter) {
      const unsigned idx = (iter + a->tid * 3) % NUM_UBOS;
      struct pipe_constant_buffer cb = {
         .buffer = ubos[idx],
         .buffer_size = sizeof(float),
      };
      struct pipe_shader_buffer sb = {
         .buffer = ssbos[idx],
         .buffer_size = 256,
      };
      pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, &cb);
      pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 1);
      pctx->launch_grid(pctx, &grid);
   }

   pctx->flush(pctx, NULL, 0);
   CHECK(agx_context(pctx)->skipped_no_program == 0);

   pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, NULL);
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0);
   pctx->bind_compute_state(pctx, NULL);
   for (unsigned i = 0; i < NUM_UBOS; ++i) {
      pipe_resource_reference(&ubos[i], NULL);
      pipe_resource_reference(&ssbos[i], NULL);
   }
   pctx->destroy(pctx);
   return NULL;
}

static void
test_concurrent_compute_sharing(struct pipe_screen *screen)
{
   struct pipe_context *creator = screen->context_create(screen, NULL, 0);
   CHECK(creator);

   void *cs = create_shared_cs(creator);

   pthread_barrier_t barrier;
   CHECK(pthread_barrier_init(&barrier, NULL, NUM_WORKERS) == 0);

   pthread_t threads[NUM_WORKERS];
   struct cs_worker_args args[NUM_WORKERS];
   for (unsigned i = 0; i < NUM_WORKERS; ++i) {
      args[i] = (struct cs_worker_args){
         .screen = screen,
         .barrier = &barrier,
         .cs = cs,
         .tid = i,
      };
      CHECK(pthread_create(&threads[i], NULL, cs_worker, &args[i]) == 0);
   }

   for (unsigned i = 0; i < NUM_WORKERS; ++i)
      CHECK(pthread_join(threads[i], NULL) == 0);

   pthread_barrier_destroy(&barrier);

   creator->delete_compute_state(creator, cs);
   creator->destroy(creator);
}

struct helper_worker_args {
   struct pipe_screen *screen;
   pthread_barrier_t *barrier;
   void *vs_pt;
   void *tes;
   void *fs;
   bool run_tess;
   unsigned tid;
};

static void *
helper_worker(void *arg)
{
   struct helper_worker_args *a = arg;
   struct pipe_context *pctx = a->screen->context_create(a->screen, NULL, 0);
   CHECK(pctx);

   struct pipe_resource *rt = create_rt(a->screen, PIPE_FORMAT_R8G8B8A8_UNORM, 1);
   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .nr_cbufs = 1,
   };
   fb.cbufs[0].texture = rt;
   fb.cbufs[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
   pctx->set_framebuffer_state(pctx, &fb);

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   struct pipe_scissor_state sc = {.minx = 0, .miny = 0, .maxx = 64, .maxy = 64};
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_scissor_states(pctx, 0, 1, &sc);

   struct pipe_blend_state bt = {0};
   bt.rt[0].colormask = PIPE_MASK_RGBA;
   void *blend = pctx->create_blend_state(pctx, &bt);
   void *zsa = pctx->create_depth_stencil_alpha_state(
      pctx, &(struct pipe_depth_stencil_alpha_state){0});
   void *velems = pctx->create_vertex_elements_state(pctx, 0, NULL);

   struct pipe_rasterizer_state rs_point = {
      .fill_front = PIPE_POLYGON_MODE_POINT,
      .fill_back = PIPE_POLYGON_MODE_POINT,
      .point_size_per_vertex = true,
      .half_pixel_center = true,
      .bottom_edge_rule = true,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .line_width = 1.0f,
      .point_size = 1.0f,
   };
   void *rs_corners = pctx->create_rasterizer_state(pctx, &rs_point);

   struct pipe_rasterizer_state rs_fill = rs_point;
   rs_fill.fill_front = rs_fill.fill_back = PIPE_POLYGON_MODE_FILL;
   rs_fill.point_size_per_vertex = false;
   void *rs_tess = pctx->create_rasterizer_state(pctx, &rs_fill);

   pctx->bind_blend_state(pctx, blend);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa);
   pctx->bind_vertex_elements_state(pctx, velems);
   pctx->bind_vs_state(pctx, a->vs_pt);
   pctx->bind_fs_state(pctx, a->fs);

   pthread_barrier_wait(a->barrier);

   /* Race on last->corner_progs lazy hash-table creation and insertion. */
   pctx->bind_rasterizer_state(pctx, rs_corners);
   for (unsigned iter = 0; iter < 8; ++iter) {
      struct pipe_draw_info info = {
         .mode = MESA_PRIM_TRIANGLES,
         .instance_count = 1,
      };
      struct pipe_draw_start_count_bias draw = {.start = 0, .count = 3};
      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
   }

   /* Race on prev_cso->passthrough_progs[] lazy creation via adjacency. */
   pctx->bind_rasterizer_state(pctx, rs_tess);
   for (unsigned iter = 0; iter < 4; ++iter) {
      struct pipe_draw_info info = {
         .mode = MESA_PRIM_TRIANGLES_ADJACENCY,
         .instance_count = 1,
      };
      struct pipe_draw_start_count_bias draw = {.start = 0, .count = 6};
      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
   }

   /* Race on vs->passthrough_tcs[patch_vertices - 1] lazy creation. */
   if (a->run_tess) {
      const float outer[4] = {2.0f, 2.0f, 2.0f, 2.0f};
      const float inner[2] = {2.0f, 2.0f};
      pctx->bind_rasterizer_state(pctx, rs_tess);
      pctx->bind_tes_state(pctx, a->tes);
      pctx->set_tess_state(pctx, outer, inner);
      for (unsigned pv = 3; pv <= 4; ++pv) {
         pctx->set_patch_vertices(pctx, pv);
         struct pipe_draw_info info = {
            .mode = MESA_PRIM_PATCHES,
            .instance_count = 1,
         };
         struct pipe_draw_start_count_bias draw = {.start = 0, .count = pv};
         pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
      }
      pctx->bind_tes_state(pctx, NULL);
   }

   pctx->flush(pctx, NULL, 0);

   struct pipe_framebuffer_state empty = {0};
   pctx->set_framebuffer_state(pctx, &empty);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->delete_blend_state(pctx, blend);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   pctx->delete_vertex_elements_state(pctx, velems);
   pctx->delete_rasterizer_state(pctx, rs_corners);
   pctx->delete_rasterizer_state(pctx, rs_tess);
   pipe_resource_reference(&rt, NULL);
   pctx->destroy(pctx);
   return NULL;
}

static void
test_concurrent_lazy_helpers(struct pipe_screen *screen)
{
   struct pipe_context *creator = screen->context_create(screen, NULL, 0);
   CHECK(creator);

   void *vs_pt = create_point_size_vs(creator);
   void *tes = create_simple_tes(creator);
   void *fs = create_const_fs(creator);
   const bool run_tess = !agx_chip_is_agx3d(agx_device(screen)->chip);

   pthread_barrier_t barrier;
   CHECK(pthread_barrier_init(&barrier, NULL, NUM_WORKERS) == 0);

   pthread_t threads[NUM_WORKERS];
   struct helper_worker_args args[NUM_WORKERS];
   for (unsigned i = 0; i < NUM_WORKERS; ++i) {
      args[i] = (struct helper_worker_args){
         .screen = screen,
         .barrier = &barrier,
         .vs_pt = vs_pt,
         .tes = tes,
         .fs = fs,
         .run_tess = run_tess,
         .tid = i,
      };
      CHECK(pthread_create(&threads[i], NULL, helper_worker, &args[i]) == 0);
   }

   for (unsigned i = 0; i < NUM_WORKERS; ++i)
      CHECK(pthread_join(threads[i], NULL) == 0);

   pthread_barrier_destroy(&barrier);

   struct agx_uncompiled_shader *vs_so = vs_pt;
   CHECK(vs_so->corner_progs != NULL);
   CHECK(vs_so->passthrough_progs[MESA_PRIM_TRIANGLES_ADJACENCY][0][0][0] !=
         NULL);
   if (run_tess && (!agx_chip_g17_m5(agx_device(screen)->chip) ||
                    agx_m5_gpu_tess(agx_context(creator)))) {
      CHECK(vs_so->passthrough_tcs[2] != NULL);
      CHECK(vs_so->passthrough_tcs[3] != NULL);
   }

   creator->delete_vs_state(creator, vs_pt);
   creator->delete_tes_state(creator, tes);
   creator->delete_fs_state(creator, fs);
   creator->destroy(creator);
}

static void *
create_m5_xfb_vs(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "shared_m5_xfb_vs");

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "in_pos");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;
   out_pos->data.explicit_xfb_buffer = 1;
   out_pos->data.xfb.buffer = 0;
   out_pos->data.xfb.stride = 16;
   out_pos->data.explicit_offset = 1;
   out_pos->data.offset = 0;

   b.shader->info.num_ubos = 1;
   nir_def *scale =
      nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                   .align_mul = 16, .range_base = 0, .range = 16);
   nir_store_var(&b, out_pos, nir_fmul(&b, nir_load_var(&b, in_pos), scale),
                 0xf);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_shader_gather_xfb_info(b.shader);
   b.shader->info.has_transform_feedback_varyings = true;
   b.shader->info.xfb_stride[0] = 4;

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
      .stream_output = {
         .num_outputs = 1,
         .stride = {4, 0, 0, 0},
         .output = {
            {
               .register_index = 0,
               .start_component = 0,
               .num_components = 4,
               .output_buffer = 0,
               .dst_offset = 0,
               .stream = 0,
            },
         },
      },
   };
   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   return vs;
}

static void *
create_m5_layer_vs(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "shared_m5_layer_vs");

   nir_variable *out_pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_variable *out_layer = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_LAYER, glsl_int_type());

   nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_def *x = nir_fadd_imm(&b, nir_fmul_imm(&b, vid, 0.5f), -0.5f);
   nir_store_var(&b, out_pos,
                 nir_vec4(&b, x, nir_imm_float(&b, 0.25f),
                          nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_store_var(&b, out_layer, nir_imm_int(&b, 1), 0x1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   return vs;
}

static void
run_m5_xfb_and_swtnl_on_ctx(struct pipe_screen *screen,
                            struct pipe_context *pctx, void *vs_xfb,
                            void *vs_layer, void *fs, float scale_factor,
                            void **out_xfb_dvs, void **out_swtnl_dvs)
{
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_resource *rt1 = create_rt(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 1);
   struct pipe_resource *rt2 = create_rt(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 2);

   struct pipe_rasterizer_state rs_tmpl = {
      .half_pixel_center = true,
      .bottom_edge_rule = true,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .line_width = 1.0f,
      .point_size = 1.0f,
   };
   void *rs = pctx->create_rasterizer_state(pctx, &rs_tmpl);
   void *zsa = pctx->create_depth_stencil_alpha_state(
      pctx, &(struct pipe_depth_stencil_alpha_state){0});
   struct pipe_blend_state bt = {0};
   bt.rt[0].colormask = PIPE_MASK_RGBA;
   void *blend = pctx->create_blend_state(pctx, &bt);
   struct pipe_vertex_element ve = {
      .src_offset = 0,
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
      .vertex_buffer_index = 0,
   };
   void *velem = pctx->create_vertex_elements_state(pctx, 1, &ve);

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   struct pipe_scissor_state sc = {.minx = 0, .miny = 0, .maxx = 64, .maxy = 64};

   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa);
   pctx->bind_blend_state(pctx, blend);
   pctx->bind_vertex_elements_state(pctx, velem);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_scissor_states(pctx, 0, 1, &sc);
   pctx->bind_fs_state(pctx, fs);

   /* 1. Exercise capture-only CPU XFB with shared vs_xfb. */
   const float verts[3][4] = {
      {1.0f, 2.0f, 3.0f, 1.0f},
      {4.0f, 5.0f, 6.0f, 1.0f},
      {7.0f, 8.0f, 9.0f, 1.0f},
   };
   const float scale[4] = {scale_factor, scale_factor, scale_factor, 1.0f};
   struct pipe_resource *vb_rsrc = pipe_buffer_create_with_data(
      pctx, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts), verts);
   struct pipe_resource *cb_rsrc = pipe_buffer_create_with_data(
      pctx, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT, sizeof(scale), scale);
   struct pipe_resource *so_rsrc = pipe_buffer_create(
      screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, sizeof(verts));
   CHECK(vb_rsrc && cb_rsrc && so_rsrc);

   struct pipe_vertex_buffer vb = {.buffer.resource = vb_rsrc};
   struct pipe_constant_buffer cb = {.buffer = cb_rsrc, .buffer_size = sizeof(scale)};
   struct pipe_stream_output_target *tgt =
      pctx->create_stream_output_target(pctx, so_rsrc, 0, sizeof(verts));
   CHECK(tgt);
   unsigned offset = 0;

   struct pipe_framebuffer_state fb1 = {
      .width = 64,
      .height = 64,
      .nr_cbufs = 1,
   };
   fb1.cbufs[0].texture = rt1;
   fb1.cbufs[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
   pctx->set_framebuffer_state(pctx, &fb1);
   pctx->set_vertex_buffers(pctx, 1, &vb);
   pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, &cb);
   pctx->set_stream_output_targets(pctx, 1, &tgt, &offset, MESA_PRIM_TRIANGLES);
   pctx->bind_vs_state(pctx, vs_xfb);
   CHECK(agx_xfb_cpu_applies(ctx, NULL));

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {.start = 0, .count = 3};
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);

   float captured[3][4] = {{0}};
   pipe_buffer_read(pctx, so_rsrc, 0, sizeof(captured), captured);
   for (unsigned v = 0; v < 3; ++v) {
      for (unsigned c = 0; c < 4; ++c) {
         const float expected = verts[v][c] * scale[c];
         CHECK(fabsf(captured[v][c] - expected) < 1e-4f);
      }
   }
   void *xfb_dvs = agx_xfb_cpu_lookup_vs(ctx, vs_xfb);
   CHECK(xfb_dvs != NULL);
   if (out_xfb_dvs)
      *out_xfb_dvs = xfb_dvs;

   pctx->set_stream_output_targets(pctx, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
   pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, NULL);

   /* 2. Exercise swtnl layered draw with shared vs_layer. */
   struct pipe_framebuffer_state fb2 = {
      .width = 64,
      .height = 64,
      .layers = 2,
      .nr_cbufs = 1,
   };
   fb2.cbufs[0].texture = rt2;
   fb2.cbufs[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
   fb2.cbufs[0].last_layer = 1;
   pctx->set_framebuffer_state(pctx, &fb2);
   pctx->bind_vs_state(pctx, vs_layer);
   CHECK(agx_swtnl_applies(ctx));
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);

   void *swtnl_dvs = agx_swtnl_lookup_shader(ctx, vs_layer);
   CHECK(swtnl_dvs != NULL);
   if (out_swtnl_dvs)
      *out_swtnl_dvs = swtnl_dvs;

   pctx->flush(pctx, NULL, 0);

   struct pipe_framebuffer_state empty = {0};
   pctx->set_framebuffer_state(pctx, &empty);
   pctx->set_vertex_buffers(pctx, 0, NULL);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->delete_blend_state(pctx, blend);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   pctx->delete_vertex_elements_state(pctx, velem);
   pctx->delete_rasterizer_state(pctx, rs);
   pipe_so_target_reference(&tgt, NULL);
   pipe_resource_reference(&so_rsrc, NULL);
   pipe_resource_reference(&cb_rsrc, NULL);
   pipe_resource_reference(&vb_rsrc, NULL);
   pipe_resource_reference(&rt1, NULL);
   pipe_resource_reference(&rt2, NULL);
}

struct m5_worker_args {
   struct pipe_screen *screen;
   struct pipe_context *pctx;
   pthread_barrier_t *barrier;
   void *vs_xfb;
   void *vs_layer;
   void *fs;
   float scale_factor;
   void *xfb_dvs;
   void *swtnl_dvs;
};

static void *
m5_worker(void *arg)
{
   struct m5_worker_args *a = arg;
   pthread_barrier_wait(a->barrier);
   for (unsigned i = 0; i < 4; ++i) {
      run_m5_xfb_and_swtnl_on_ctx(a->screen, a->pctx, a->vs_xfb, a->vs_layer,
                                  a->fs, a->scale_factor + (float)i,
                                  &a->xfb_dvs, &a->swtnl_dvs);
   }
   return NULL;
}

static void
test_m5_cross_context_draw_shaders(struct pipe_screen *screen)
{
   if (!agx_chip_g17_m5(agx_device(screen)->chip))
      return;

   /* Context 1 creates the shared shaders, runs XFB + swtnl, and is then
    * destroyed completely before Context 2 and Context 3 draw with them. */
   struct pipe_context *ctx1 = screen->context_create(screen, NULL, 0);
   CHECK(ctx1);
   void *vs_xfb = create_m5_xfb_vs(ctx1);
   void *vs_layer = create_m5_layer_vs(ctx1);
   void *fs = create_const_fs(ctx1);

   CHECK(((struct agx_uncompiled_shader *)vs_xfb)->xfb_cpu_eligible);
   run_m5_xfb_and_swtnl_on_ctx(screen, ctx1, vs_xfb, vs_layer, fs, 2.0f, NULL,
                               NULL);
   ctx1->destroy(ctx1);

   /* Context 2 and Context 3 concurrently draw with the surviving shared
    * shaders after ctx1 (and its draw_contexts) have been destroyed. */
   struct pipe_context *ctx2 = screen->context_create(screen, NULL, 0);
   struct pipe_context *ctx3 = screen->context_create(screen, NULL, 0);
   CHECK(ctx2 && ctx3);

   pthread_barrier_t barrier;
   CHECK(pthread_barrier_init(&barrier, NULL, 2) == 0);

   struct m5_worker_args w2 = {
      .screen = screen,
      .pctx = ctx2,
      .barrier = &barrier,
      .vs_xfb = vs_xfb,
      .vs_layer = vs_layer,
      .fs = fs,
      .scale_factor = 3.0f,
   };
   struct m5_worker_args w3 = {
      .screen = screen,
      .pctx = ctx3,
      .barrier = &barrier,
      .vs_xfb = vs_xfb,
      .vs_layer = vs_layer,
      .fs = fs,
      .scale_factor = 5.0f,
   };

   pthread_t t2, t3;
   CHECK(pthread_create(&t2, NULL, m5_worker, &w2) == 0);
   CHECK(pthread_create(&t3, NULL, m5_worker, &w3) == 0);
   CHECK(pthread_join(t2, NULL) == 0);
   CHECK(pthread_join(t3, NULL) == 0);
   pthread_barrier_destroy(&barrier);

   /* Each context must have its own private draw_context shader instances. */
   CHECK(w2.xfb_dvs != NULL && w3.xfb_dvs != NULL && w2.xfb_dvs != w3.xfb_dvs);
   CHECK(w2.swtnl_dvs != NULL && w3.swtnl_dvs != NULL &&
         w2.swtnl_dvs != w3.swtnl_dvs);

   /* Destroy ctx2 while ctx3 continues using and then deletes the shaders. */
   ctx2->destroy(ctx2);
   run_m5_xfb_and_swtnl_on_ctx(screen, ctx3, vs_xfb, vs_layer, fs, 7.0f, NULL,
                               NULL);

   struct agx_uncompiled_shader saved_xfb = {
      .id = ((struct agx_uncompiled_shader *)vs_xfb)->id,
   };
   struct agx_uncompiled_shader saved_layer = {
      .id = ((struct agx_uncompiled_shader *)vs_layer)->id,
   };
   ctx3->delete_vs_state(ctx3, vs_xfb);
   ctx3->delete_vs_state(ctx3, vs_layer);
   ctx3->delete_fs_state(ctx3, fs);
   CHECK(agx_xfb_cpu_lookup_vs(agx_context(ctx3), &saved_xfb) == NULL);
   CHECK(agx_swtnl_lookup_shader(agx_context(ctx3), &saved_layer) == NULL);
   ctx3->destroy(ctx3);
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
   CHECK(screen->caps.shareable_shaders);

   test_concurrent_graphics_sharing(screen);
   test_concurrent_compute_sharing(screen);
   test_concurrent_lazy_helpers(screen);
   test_m5_cross_context_draw_shaders(screen);

   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
