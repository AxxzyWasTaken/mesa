/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Unit tests for Gallium progressive geometry heap sizing, heap/scratch idle
 * trim, and idle batch retirement across flush, resource, barrier, and fence
 * paths (both raw agx_context and u_threaded_context).
 *
 * Runs against the no-op DRM shim with mocked kernel submit/syncobj completion
 * so no GPU execution is required.
 */
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "compiler/nir/nir_builder.h"
#include "poly/geometry.h"
#include "util/driconf.h"
#include "util/os_time.h"
#include "util/u_inlines.h"
#include "util/u_threaded_context.h"
#include "util/xmlconfig.h"
#include "agx_compile.h"
#include "agx_fence.h"
#include "agx_state.h"

/* after agx_state.h, as in the other gallium tests */
#include "agx_public.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static bool polls_pending;
static unsigned blocking_waits;
static unsigned submit_calls;

/* Give every created syncobj a distinct handle instead of the shim's fixed 1. */
int
drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   static uint32_t next_handle = 100;
   *handle = next_handle++;
   return 0;
}

int
drmSyncobjWait(int fd, uint32_t *handles, unsigned count, int64_t timeout,
               unsigned flags, uint32_t *first_signaled)
{
   if (timeout != 0)
      blocking_waits++;

   if (polls_pending && timeout == 0)
      return -ETIME;

   if (first_signaled)
      *first_signaled = 0;
   return 0;
}

static int
submit_ok(struct agx_device *dev, struct drm_asahi_submit *submit,
          struct agx_submit_virt *virt)
{
   submit_calls++;
   return 0;
}

static struct agx_bo *(*real_bo_alloc)(struct agx_device *dev, size_t size,
                                       size_t align, enum agx_bo_flags flags,
                                       struct agx_va *va);
static size_t fail_bo_alloc_min_size;
static bool fail_bo_alloc_active;
static unsigned fail_bo_alloc_hits;

static struct agx_bo *
maybe_fail_bo_alloc(struct agx_device *dev, size_t size, size_t align,
                    enum agx_bo_flags flags, struct agx_va *va)
{
   if (fail_bo_alloc_active && size >= fail_bo_alloc_min_size) {
      fail_bo_alloc_hits++;
      errno = ENOMEM;
      return NULL;
   }
   return real_bo_alloc(dev, size, align, flags, va);
}

static struct agx_batch *
get_init_batch(struct agx_context *ctx)
{
   struct agx_batch *b = agx_get_batch(ctx);
   b->initialized = true;
   return b;
}

static void
submit_dummy_compute(struct agx_context *ctx, struct agx_batch *batch)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   if (agx_chip_is_agx3d(dev->chip)) {
      if (!batch->cdm.bo)
         batch->cdm = agx_encoder_allocate(batch, dev);
      struct agx_cdm_dispatch d = {.start = 0, .end = 64};
      util_dynarray_append(&batch->cdm_dispatch, d);
   }
   struct drm_asahi_cmd_compute c = {0};
   agx_batch_submit(ctx, batch, &c, NULL);
}

static void
test_geometry_heap_target_size(void)
{
   const uint32_t mib = 1u << 20;
   const uint64_t gib = 1ull << 30;

   /* RAM-capped maximum matches Borealis hk_geometry_heap_max_size_B(). */
   CHECK(agx_geometry_heap_max_size_B(0) == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
   CHECK(agx_geometry_heap_max_size_B(7 * gib) == 128 * mib);
   CHECK(agx_geometry_heap_max_size_B(8 * gib) == 256 * mib);
   CHECK(agx_geometry_heap_max_size_B(16 * gib) == 512 * mib);
   CHECK(agx_geometry_heap_max_size_B(64 * gib) == AGX_GEOMETRY_HEAP_MAX_SIZE_B);

   /* Default initial target is always 128 MiB so fresh-context indirect GS and
    * tessellation draws never overflow below the upstream 128 MiB budget. */
   CHECK(agx_geometry_heap_target_size(16 * gib, 0, 0) ==
         AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
   CHECK(agx_geometry_heap_target_size(16 * gib, 0, 4 * mib) ==
         AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
   CHECK(agx_geometry_heap_target_size(16 * gib, 0, 128 * mib) == 128 * mib);
   CHECK(agx_geometry_heap_target_size(16 * gib, 0, 160 * mib) == 256 * mib);
   CHECK(agx_geometry_heap_target_size(16 * gib, 256 * mib, 64 * mib) ==
         256 * mib);
   CHECK(agx_geometry_heap_target_size(16 * gib, 256 * mib, 300 * mib) ==
         512 * mib);
   CHECK(agx_geometry_heap_target_size(16 * gib, 0, 1024 * mib) ==
         AGX_GEOMETRY_HEAP_MAX_SIZE_B);
   /* On <= 7.x GiB systems, max stays clamped at 128 MiB. */
   CHECK(agx_geometry_heap_target_size(7 * gib, 0, 256 * mib) == 128 * mib);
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
      MESA_SHADER_VERTEX, &agx_nir_options, "idle-mem VS");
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
create_fs_solid(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "idle-mem FS");
   b.shader->info.io_lowered = true;
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *col = nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f);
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

static void *
create_gs_pass(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "idle-mem GS");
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

   for (unsigned v = 0; v < 3; ++v) {
      nir_def *value = nir_load_array_var_imm(&b, in, v);
      nir_store_var(&b, pos, value, 0xf);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   nir_shader_gather_info(b.shader, b.impl);

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *gs = pctx->create_gs_state(pctx, &state);
   CHECK(gs);
   return gs;
}

static void *
create_tes_tri(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TESS_EVAL, &agx_nir_options, "idle-mem TES");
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

static void
setup_minimal_draw_state(struct pipe_screen *screen, struct pipe_context *pctx,
                         struct pipe_resource **rt_out, void **blend_out,
                         void **rast_out, void **dsa_out, void **velems_out)
{
   struct pipe_resource rt_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &rt_templ);
   CHECK(rt);

   struct pipe_surface surf = {
      .texture = rt,
      .format = rt->format,
   };
   struct pipe_framebuffer_state fb = {
      .width = 16,
      .height = 16,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = surf,
   };
   pctx->set_framebuffer_state(pctx, &fb);

   struct pipe_viewport_state vp = {
      .scale = {8.0f, 8.0f, 0.5f},
      .translate = {8.0f, 8.0f, 0.5f},
   };
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   struct pipe_scissor_state sc = {.maxx = 16, .maxy = 16};
   pctx->set_scissor_states(pctx, 0, 1, &sc);

   struct pipe_blend_state blend = {0};
   blend.rt[0].colormask = PIPE_MASK_RGBA;
   void *blend_cso = pctx->create_blend_state(pctx, &blend);
   pctx->bind_blend_state(pctx, blend_cso);

   struct pipe_rasterizer_state rast = {
      .half_pixel_center = 1,
      .bottom_edge_rule = 1,
      .depth_clip_near = 1,
      .depth_clip_far = 1,
      .line_width = 1.0f,
   };
   void *rast_cso = pctx->create_rasterizer_state(pctx, &rast);
   pctx->bind_rasterizer_state(pctx, rast_cso);

   struct pipe_depth_stencil_alpha_state dsa = {0};
   void *dsa_cso = pctx->create_depth_stencil_alpha_state(pctx, &dsa);
   pctx->bind_depth_stencil_alpha_state(pctx, dsa_cso);

   void *velems_cso = pctx->create_vertex_elements_state(pctx, 0, NULL);
   pctx->bind_vertex_elements_state(pctx, velems_cso);

   *rt_out = rt;
   *blend_out = blend_cso;
   *rast_out = rast_cso;
   *dsa_out = dsa_cso;
   *velems_out = velems_cso;
}

/* Regression test: fresh contexts must receive the full 128 MiB geometry heap
 * on their very first geometry-shader (indirect / primitive-restart) draw and
 * very first indirect tessellation draw, and again after 5s idle trim, so
 * first draws never overflow an undersized initial heap and drop to black.
 */
static void
test_fresh_context_first_gs_and_indirect_tess_draws(struct pipe_screen *screen)
{
   struct pipe_resource *indirect_buf = pipe_buffer_create(
      screen, PIPE_BIND_CUSTOM, PIPE_USAGE_DEFAULT, 64);
   CHECK(indirect_buf);
   struct pipe_resource *ib = pipe_buffer_create(
      screen, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, 64);
   CHECK(ib);

   /* 1. Fresh context: first indirect geometry-shader draw gets 128 MiB. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      polls_pending = false;

      struct pipe_resource *rt = NULL;
      void *blend, *rast, *dsa, *velems;
      setup_minimal_draw_state(screen, pctx, &rt, &blend, &rast, &dsa, &velems);
      void *vs = create_vs_var0(pctx);
      void *fs = create_fs_solid(pctx);
      void *gs = create_gs_pass(pctx);
      pctx->bind_vs_state(pctx, vs);
      pctx->bind_fs_state(pctx, fs);
      pctx->bind_gs_state(pctx, gs);

      CHECK(ctx->heap == NULL);
      struct pipe_draw_info info = {
         .mode = MESA_PRIM_TRIANGLES,
         .instance_count = 1,
      };
      struct pipe_draw_indirect_info indirect = {
         .buffer = indirect_buf,
         .draw_count = 1,
         .stride = 16,
      };
      pctx->draw_vbo(pctx, &info, 0, &indirect, NULL, 1);

      CHECK(ctx->batch && ctx->batch->heap != 0 && ctx->batch->heap_rsrc);
      CHECK(ctx->batch->heap_rsrc->width0 == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
      CHECK(ctx->batch->heap_cpu != NULL);
      CHECK(ctx->batch->heap_cpu->size == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
      CHECK(!(agx_resource(ctx->batch->heap_rsrc)->bo->flags & AGX_BO_WRITEBACK));

      const unsigned prev_submits = submit_calls;
      pctx->flush(pctx, NULL, 0);
      CHECK(submit_calls > prev_submits);
      CHECK(ctx->heap_batch_refs == 0);

      /* First primitive-restart GS draw after 5s idle trim also gets 128 MiB. */
      CHECK(agx_context_trim_heap_if_idle(
         ctx, ctx->heap_last_used_ns + AGX_GEOMETRY_HEAP_IDLE_NS,
         AGX_GEOMETRY_HEAP_IDLE_NS));
      CHECK(ctx->heap == NULL);

      struct pipe_draw_info restart_info = {
         .mode = MESA_PRIM_TRIANGLE_STRIP,
         .index_size = 2,
         .index.resource = ib,
         .primitive_restart = true,
         .restart_index = 0xffffu,
         .instance_count = 1,
      };
      struct pipe_draw_start_count_bias draw = {.count = 3};
      pctx->draw_vbo(pctx, &restart_info, 0, NULL, &draw, 1);
      CHECK(ctx->batch && ctx->batch->heap != 0 && ctx->batch->heap_rsrc);
      CHECK(ctx->batch->heap_rsrc->width0 == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
      CHECK(ctx->batch->heap_cpu->size == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);

      pctx->flush(pctx, NULL, 0);
      pctx->bind_gs_state(pctx, NULL);
      pctx->bind_vs_state(pctx, NULL);
      pctx->bind_fs_state(pctx, NULL);
      pctx->delete_gs_state(pctx, gs);
      pctx->delete_vs_state(pctx, vs);
      pctx->delete_fs_state(pctx, fs);
      pctx->delete_vertex_elements_state(pctx, velems);
      pctx->delete_depth_stencil_alpha_state(pctx, dsa);
      pctx->delete_rasterizer_state(pctx, rast);
      pctx->delete_blend_state(pctx, blend);
      pipe_resource_reference(&rt, NULL);
      pctx->destroy(pctx);
   }

   /* 2. Fresh context: first indirect tessellation draw gets full 128 MiB. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      polls_pending = false;

      struct pipe_resource *rt = NULL;
      void *blend, *rast, *dsa, *velems;
      setup_minimal_draw_state(screen, pctx, &rt, &blend, &rast, &dsa, &velems);
      void *vs = create_vs_var0(pctx);
      void *fs = create_fs_solid(pctx);
      void *tes = create_tes_tri(pctx);
      pctx->bind_vs_state(pctx, vs);
      pctx->bind_fs_state(pctx, fs);
      pctx->bind_tes_state(pctx, tes);
      pctx->set_patch_vertices(pctx, 3);
      pctx->set_tess_state(pctx, (float[]){8, 8, 8, 8}, (float[]){8, 8});

      CHECK(ctx->heap == NULL);
      struct pipe_draw_info patch_info = {
         .mode = MESA_PRIM_PATCHES,
         .instance_count = 1,
      };
      struct pipe_draw_indirect_info indirect = {
         .buffer = indirect_buf,
         .draw_count = 1,
         .stride = 16,
      };
      pctx->draw_vbo(pctx, &patch_info, 0, &indirect, NULL, 1);

      CHECK(ctx->batch && ctx->batch->heap != 0 && ctx->batch->heap_rsrc);
      CHECK(ctx->batch->heap_rsrc->width0 == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
      CHECK(ctx->batch->heap_cpu != NULL);
      CHECK(ctx->batch->heap_cpu->size == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);

      const unsigned prev_submits = submit_calls;
      pctx->flush(pctx, NULL, 0);
      CHECK(ctx->heap_batch_refs == 0);

      /* Under the noop drm-shim on G18G, the first indirect tessellation setup
       * compute dispatch does not execute on real hardware to populate the
       * GPU-written INDIRECT_LOCAL workgroup size, so agx_g18_indirect_empty()
       * fails submit and faults the context. Verify the idle-trim fault guard
       * on G18G and exercise full post-flush trim + re-materialization on chips
       * whose indirect submission completes under the noop shim. */
      if (!agx_chip_is_agx3d(agx_device(screen)->chip)) {
         CHECK(submit_calls > prev_submits);
         CHECK(!p_atomic_read(&ctx->any_faults));

         /* Re-use after 5s idle trim also re-materializes the full 128 MiB heap. */
         CHECK(agx_context_trim_heap_if_idle(
            ctx, ctx->heap_last_used_ns + AGX_GEOMETRY_HEAP_IDLE_NS,
            AGX_GEOMETRY_HEAP_IDLE_NS));
         CHECK(ctx->heap == NULL);

         pctx->draw_vbo(pctx, &patch_info, 0, &indirect, NULL, 1);
         CHECK(ctx->batch && ctx->batch->heap != 0 && ctx->batch->heap_rsrc);
         CHECK(ctx->batch->heap_rsrc->width0 == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
         CHECK(ctx->batch->heap_cpu->size == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);

         pctx->flush(pctx, NULL, 0);
      } else {
         CHECK(!agx_context_trim_heap_if_idle(
            ctx, ctx->heap_last_used_ns + AGX_GEOMETRY_HEAP_IDLE_NS,
            AGX_GEOMETRY_HEAP_IDLE_NS));
      }
      pctx->bind_tes_state(pctx, NULL);
      pctx->bind_vs_state(pctx, NULL);
      pctx->bind_fs_state(pctx, NULL);
      pctx->delete_tes_state(pctx, tes);
      pctx->delete_vs_state(pctx, vs);
      pctx->delete_fs_state(pctx, fs);
      pctx->delete_vertex_elements_state(pctx, velems);
      pctx->delete_depth_stencil_alpha_state(pctx, dsa);
      pctx->delete_rasterizer_state(pctx, rast);
      pctx->delete_blend_state(pctx, blend);
      pipe_resource_reference(&rt, NULL);
      pctx->destroy(pctx);
   }

   pipe_resource_reference(&ib, NULL);
   pipe_resource_reference(&indirect_buf, NULL);
}

static void
test_geometry_heap_progressive_growth_and_oom(struct pipe_screen *screen)
{
   const uint32_t mib = 1u << 20;
   const uint64_t gib = 1ull << 30;
   struct agx_device *dev = agx_device(screen);
   const uint64_t saved_ram_B = dev->total_ram_B;
   dev->total_ram_B = 16 * gib; /* allows 128 -> 256 -> 512 MiB growth */

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   polls_pending = true;
   CHECK(ctx->heap == NULL);
   CHECK(ctx->heap_size_B == 0);
   CHECK(ctx->heap_batch_refs == 0);

   /* 1. First geometry heap starts at 128 MiB (WC, non-writeback). */
   struct agx_batch *b1 = get_init_batch(ctx);
   uint64_t h1 = agx_batch_heap_sized(b1, 0);
   CHECK(h1 != 0);
   CHECK(ctx->heap != NULL);
   CHECK(ctx->heap->width0 == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
   CHECK(ctx->heap_size_B == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
   CHECK(ctx->heap_batch_refs == 1);
   CHECK(b1->heap_rsrc == ctx->heap);
   CHECK(b1->heap_cpu != NULL);
   CHECK(b1->heap_cpu->size == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
   CHECK(b1->heap_cpu->base == agx_resource(ctx->heap)->bo->va->addr);
   CHECK(!(agx_resource(ctx->heap)->bo->flags & AGX_BO_WRITEBACK));

   /* Non-overflow usage (even >50%) must NOT grow above 128 MiB. */
   b1->heap_cpu->bottom =
      (AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B * 3 / 4) / POLY_HEAP_UNIT_B;
   submit_dummy_compute(ctx, b1);
   CHECK(agx_batch_is_submitted(b1));
   polls_pending = false;
   CHECK(agx_reap_completed_batches(ctx) == 1);
   CHECK(ctx->heap_batch_refs == 0);
   CHECK(ctx->heap_size_B == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);
   CHECK(ctx->heap != NULL &&
         ctx->heap->width0 == AGX_GEOMETRY_HEAP_DEFAULT_SIZE_B);

   /* 2. POLY_HEAP_REFUSED_ROOM overflow at 128 MiB doubles target to 256 MiB
    * and immediately drops the undersized 128 MiB cached heap once idle. */
   polls_pending = true;
   struct agx_batch *b2 = get_init_batch(ctx);
   CHECK(agx_batch_heap_sized(b2, 0) != 0);
   b2->heap_cpu->refused = POLY_HEAP_REFUSED_ROOM;
   submit_dummy_compute(ctx, b2);
   polls_pending = false;
   CHECK(agx_reap_completed_batches(ctx) == 1);
   CHECK(ctx->heap_batch_refs == 0);
   CHECK(ctx->heap_size_B == 256 * mib);
   CHECK(ctx->heap == NULL);

   /* 3. Next batch materializes 256 MiB; large_demand overflow doubles to
    * 512 MiB cap. */
   polls_pending = true;
   struct agx_batch *b3 = get_init_batch(ctx);
   CHECK(agx_batch_heap_sized(b3, 0) != 0);
   CHECK(ctx->heap != NULL && ctx->heap->width0 == 256 * mib);
   CHECK(b3->heap_cpu->size == 256 * mib);
   const uint32_t cap256 = (256 * mib) / POLY_HEAP_UNIT_B;
   b3->heap_cpu->large_demand = (cap256 / POLY_HEAP_LARGE_QUANTUM) + 1;
   submit_dummy_compute(ctx, b3);
   polls_pending = false;
   CHECK(agx_reap_completed_batches(ctx) == 1);
   CHECK(ctx->heap_size_B == AGX_GEOMETRY_HEAP_MAX_SIZE_B);
   CHECK(ctx->heap == NULL);

   /* 4. Overflow at 512 MiB cap logs once and keeps the 512 MiB heap cached. */
   polls_pending = true;
   struct agx_batch *b4 = get_init_batch(ctx);
   CHECK(agx_batch_heap_sized(b4, 0) != 0);
   CHECK(ctx->heap != NULL &&
         ctx->heap->width0 == AGX_GEOMETRY_HEAP_MAX_SIZE_B);
   CHECK(!ctx->heap_drop_logged);
   b4->heap_cpu->bottom =
      (AGX_GEOMETRY_HEAP_MAX_SIZE_B / POLY_HEAP_UNIT_B) + 1;
   submit_dummy_compute(ctx, b4);
   polls_pending = false;
   CHECK(agx_reap_completed_batches(ctx) == 1);
   CHECK(ctx->heap_size_B == AGX_GEOMETRY_HEAP_MAX_SIZE_B);
   CHECK(ctx->heap_drop_logged);
   CHECK(ctx->heap != NULL &&
         ctx->heap->width0 == AGX_GEOMETRY_HEAP_MAX_SIZE_B);

   pctx->destroy(pctx);

   /* 5. Concurrent batch isolation: an in-flight batch retains its original
    * 128 MiB heap_rsrc even when a newer batch grows ctx->heap to 256 MiB. */
   pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   ctx = agx_context(pctx);
   polls_pending = true;

   struct agx_batch *ba = get_init_batch(ctx);
   CHECK(agx_batch_heap_sized(ba, 0) != 0);
   struct pipe_resource *rsrc_a = ba->heap_rsrc;
   CHECK(rsrc_a != NULL && rsrc_a->width0 == 128 * mib);
   submit_dummy_compute(ctx, ba);
   CHECK(agx_batch_is_submitted(ba));
   CHECK(ctx->heap_batch_refs == 1);

   struct agx_batch *bb = get_init_batch(ctx);
   CHECK(agx_batch_heap_sized(bb, 256 * mib) != 0);
   CHECK(bb->heap_rsrc != NULL && bb->heap_rsrc->width0 == 256 * mib);
   CHECK(bb->heap_rsrc != rsrc_a);
   CHECK(ba->heap_rsrc == rsrc_a);
   CHECK(ctx->heap == bb->heap_rsrc);
   CHECK(ctx->heap_batch_refs == 2);
   submit_dummy_compute(ctx, bb);

   polls_pending = false;
   CHECK(agx_reap_completed_batches(ctx) == 2);
   CHECK(ctx->heap_batch_refs == 0);
   pctx->destroy(pctx);

   /* 6. Growth OOM fallback: when growing 128 MiB -> 256 MiB fails bo_alloc,
    * retain the existing 128 MiB heap and advertise its exact 128 MiB size. */
   agx_bo_cache_evict_all(dev);
   pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   ctx = agx_context(pctx);
   polls_pending = false;

   struct agx_batch *b_init = get_init_batch(ctx);
   CHECK(agx_batch_heap_sized(b_init, 0) != 0);
   struct pipe_resource *small_heap = ctx->heap;
   CHECK(small_heap != NULL && small_heap->width0 == 128 * mib);
   submit_dummy_compute(ctx, b_init);
   CHECK(ctx->heap_batch_refs == 0);

   agx_bo_cache_evict_all(dev);
   fail_bo_alloc_min_size = 256 * mib;
   fail_bo_alloc_hits = 0;
   fail_bo_alloc_active = true;
   struct agx_batch *b_oom = get_init_batch(ctx);
   uint64_t oom_heap = agx_batch_heap_sized(b_oom, 256 * mib);
   fail_bo_alloc_active = false;
   CHECK(oom_heap != 0);
   CHECK(fail_bo_alloc_hits >= 1);
   CHECK(!agx_batch_alloc_failed(b_oom));
   CHECK(b_oom->heap_rsrc == small_heap);
   CHECK(b_oom->heap_cpu->size == 128 * mib);
   submit_dummy_compute(ctx, b_oom);
   CHECK(ctx->heap_batch_refs == 0);
   /* ctx->heap_size_B is 256 MiB while small_heap was 128 MiB, so cleanup
    * dropped the undersized small_heap once heap_batch_refs returned to 0. */
   CHECK(ctx->heap == NULL);

   /* 7. Initial OOM with no existing heap marks the batch alloc-failed and
    * leaves heap_batch_refs at 0. */
   agx_bo_cache_evict_all(dev);
   fail_bo_alloc_min_size = 128 * mib;
   fail_bo_alloc_hits = 0;
   fail_bo_alloc_active = true;
   struct agx_batch *b_fail = get_init_batch(ctx);
   uint64_t fail_heap = agx_batch_heap_sized(b_fail, 0);
   fail_bo_alloc_active = false;
   CHECK(fail_heap == 0);
   CHECK(fail_bo_alloc_hits >= 1);
   CHECK(agx_batch_alloc_failed(b_fail));
   CHECK(b_fail->heap_rsrc == NULL);
   CHECK(ctx->heap_batch_refs == 0);
   agx_batch_drop_alloc_failed(ctx, b_fail);
   CHECK(!p_atomic_read(&ctx->any_faults));
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_UNKNOWN_CONTEXT_RESET);

   pctx->destroy(pctx);
   dev->total_ram_B = saved_ram_B;
}

static void
test_heap_and_scratch_idle_trim(struct pipe_screen *screen)
{
   const uint32_t mib = 1u << 20;
   const uint64_t gib = 1ull << 30;
   struct agx_device *dev = agx_device(screen);
   const uint64_t saved_ram_B = dev->total_ram_B;
   dev->total_ram_B = 16 * gib;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   /* Allocate a 256 MiB geometry heap and FS scratch buffer in one batch. */
   polls_pending = true;
   struct agx_batch *b = get_init_batch(ctx);
   CHECK(agx_batch_heap_sized(b, 256 * mib) != 0);
   CHECK(agx_scratch_alloc(&ctx->scratch_fs, 64, 1));
   CHECK(ctx->scratch_fs.buf != NULL);
   b->fs_scratch = true;

   const int64_t far_future =
      os_time_get_nano() + 60ll * 1000 * 1000 * 1000;

   /* Active batch pins both heap and scratch: idle trim must refuse. */
   CHECK(!agx_context_trim_heap_if_idle(ctx, far_future,
                                        AGX_GEOMETRY_HEAP_IDLE_NS));
   CHECK(ctx->heap != NULL);
   CHECK(agx_context_trim_scratch_if_idle(ctx, far_future,
                                          AGX_SCRATCH_IDLE_TRIM_NS) == 0);
   CHECK(ctx->scratch_fs.buf != NULL);

   /* Submitted (in-flight) batch also pins both heap and scratch. */
   submit_dummy_compute(ctx, b);
   CHECK(agx_batch_is_submitted(b));
   CHECK(!agx_context_trim_heap_if_idle(ctx, far_future,
                                        AGX_GEOMETRY_HEAP_IDLE_NS));
   CHECK(ctx->heap != NULL);
   CHECK(agx_context_trim_scratch_if_idle(ctx, far_future,
                                          AGX_SCRATCH_IDLE_TRIM_NS) == 0);
   CHECK(ctx->scratch_fs.buf != NULL);

   /* Retire the batch so the context becomes idle. */
   polls_pending = false;
   CHECK(agx_reap_completed_batches(ctx) == 1);
   CHECK(ctx->heap_batch_refs == 0);
   CHECK(BITSET_IS_EMPTY(ctx->batches.active));
   CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
   CHECK(ctx->heap_last_used_ns > 0);
   CHECK(ctx->scratch_fs.last_used_ns > 0);

   /* Before idle timeout: neither heap nor scratch is trimmed. */
   CHECK(!agx_context_trim_heap_if_idle(
      ctx, ctx->heap_last_used_ns + AGX_GEOMETRY_HEAP_IDLE_NS - 1,
      AGX_GEOMETRY_HEAP_IDLE_NS));
   CHECK(ctx->heap != NULL);
   CHECK(agx_context_trim_scratch_if_idle(
      ctx, ctx->scratch_fs.last_used_ns + AGX_SCRATCH_IDLE_TRIM_NS - 1,
      AGX_SCRATCH_IDLE_TRIM_NS) == 0);
   CHECK(ctx->scratch_fs.buf != NULL);

   /* Quarantined contexts must never trim live resources. */
   ctx->submit_quarantined = true;
   CHECK(!agx_context_trim_heap_if_idle(ctx, far_future,
                                        AGX_GEOMETRY_HEAP_IDLE_NS));
   CHECK(agx_context_trim_scratch_if_idle(ctx, far_future,
                                          AGX_SCRATCH_IDLE_TRIM_NS) == 0);
   ctx->submit_quarantined = false;

   /* Past idle timeout: heap frees while preserving ctx->heap_size_B peak,
    * and scratch frees its backing BO. */
   CHECK(agx_context_trim_heap_if_idle(
      ctx, ctx->heap_last_used_ns + AGX_GEOMETRY_HEAP_IDLE_NS,
      AGX_GEOMETRY_HEAP_IDLE_NS));
   CHECK(ctx->heap == NULL);
   CHECK(ctx->heap_size_B == 256 * mib);

   CHECK(agx_context_trim_scratch_if_idle(
      ctx, ctx->scratch_fs.last_used_ns + AGX_SCRATCH_IDLE_TRIM_NS,
      AGX_SCRATCH_IDLE_TRIM_NS) > 0);
   CHECK(ctx->scratch_fs.buf == NULL);

   /* Re-use after trim re-materializes the heap at the preserved 256 MiB peak. */
   struct agx_batch *b2 = get_init_batch(ctx);
   CHECK(agx_batch_heap_sized(b2, 0) != 0);
   CHECK(ctx->heap != NULL && ctx->heap->width0 == 256 * mib);
   submit_dummy_compute(ctx, b2);

   pctx->destroy(pctx);
   dev->total_ram_B = saved_ram_B;
}

static void
test_idle_batch_retirement_paths(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const size_t probe_sz = 1u << 20;

   /* Force synchronous queue mode to verify reaping is NOT gated on
    * ctx->async_submit. */
   dev->params.features &= ~DRM_ASAHI_FEATURE_ASYNC_SUBMIT;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   /* 1. Drain > 2 signaled batches in a single agx_batch_submit() call and
    * verify pinned BOs return to bo_cache. */
   agx_bo_cache_evict_all(dev);
   polls_pending = true;
   struct agx_bo *probes[4];
   for (unsigned i = 0; i < ARRAY_SIZE(probes); i++) {
      probes[i] = agx_bo_create(dev, probe_sz, AIL_PAGESIZE, 0, "probe");
      CHECK(probes[i] != NULL);
      struct agx_batch *b = agx_get_batch(ctx);
      agx_batch_add_bo(b, probes[i]);
      submit_dummy_compute(ctx, b);
      CHECK(agx_batch_is_submitted(b));
      /* Drop our extra ref so only the submitted batch pins the BO. */
      agx_bo_unreference(dev, probes[i]);
      CHECK(p_atomic_read(&probes[i]->refcnt) == 1);
   }
   CHECK(!ctx->async_submit);
   CHECK(dev->bo_cache.size == 0);

   /* All 4 complete; submitting a 5th drains all 4 (not capped at 2). */
   polls_pending = false;
   struct agx_batch *b5 = agx_get_batch(ctx);
   submit_dummy_compute(ctx, b5);
   CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
   CHECK(dev->bo_cache.size >= ARRAY_SIZE(probes) * probe_sz);

   /* 2. Sync-queue plain agx_flush() reaps signaled batches without stalling on
    * unsignaled ones. */
   agx_bo_cache_evict_all(dev);
   polls_pending = true;
   blocking_waits = 0;
   struct agx_bo *p_flush =
      agx_bo_create(dev, probe_sz, AIL_PAGESIZE, 0, "probe-flush");
   CHECK(p_flush != NULL);
   struct agx_batch *bf = agx_get_batch(ctx);
   agx_batch_add_bo(bf, p_flush);
   submit_dummy_compute(ctx, bf);
   agx_bo_unreference(dev, p_flush);
   CHECK(agx_batch_is_submitted(bf));

   /* Still pending: flush must NOT block and leaves bf in submitted. */
   pctx->flush(pctx, NULL, 0);
   CHECK(blocking_waits == 0);
   CHECK(agx_batch_is_submitted(bf));
   CHECK(dev->bo_cache.size == 0);

   /* Once signaled: plain flush reaps bf and returns p_flush to bo_cache. */
   polls_pending = false;
   pctx->flush(pctx, NULL, 0);
   CHECK(blocking_waits == 0);
   CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
   CHECK(dev->bo_cache.size >= probe_sz);

   /* 3. agx_flush_resource() and agx_texture_barrier() reap signaled batches. */
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *tex = screen->resource_create(screen, &templ);
   CHECK(tex != NULL);

   polls_pending = true;
   struct agx_batch *br = agx_get_batch(ctx);
   submit_dummy_compute(ctx, br);
   CHECK(agx_batch_is_submitted(br));
   polls_pending = false;
   pctx->flush_resource(pctx, tex);
   CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));

   polls_pending = true;
   struct agx_batch *bt = agx_get_batch(ctx);
   submit_dummy_compute(ctx, bt);
   CHECK(agx_batch_is_submitted(bt));
   polls_pending = false;
   pctx->texture_barrier(pctx, 0);
   CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));

   pipe_resource_reference(&tex, NULL);

   /* 4. agx_fence_finish() on a raw agx_context reaps completed batches on
    * both freshly signaled and already-signaled fence paths. */
   polls_pending = true;
   struct agx_batch *bfn = agx_get_batch(ctx);
   submit_dummy_compute(ctx, bfn);
   struct pipe_fence_handle *fence = NULL;
   pctx->flush(pctx, &fence, 0);
   CHECK(fence != NULL);
   CHECK(agx_batch_is_submitted(bfn));

   polls_pending = false;
   CHECK(screen->fence_finish(screen, pctx, fence, 0));
   CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));

   /* Already-signaled fence fast path also reaps newly completed batches. */
   polls_pending = true;
   struct agx_batch *bfn2 = agx_get_batch(ctx);
   submit_dummy_compute(ctx, bfn2);
   CHECK(agx_batch_is_submitted(bfn2));
   polls_pending = false;
   CHECK(p_atomic_read(&fence->signaled));
   CHECK(screen->fence_finish(screen, pctx, fence, 0));
   CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));

   /* NULL context argument to fence_finish remains safe. */
   CHECK(screen->fence_finish(screen, NULL, fence, 0));

   screen->fence_reference(screen, &fence, NULL);
   pctx->destroy(pctx);

   /* 5. agx_fence_finish() with u_threaded_context: reaps when driver thread
    * is idle without flushing buffered frontend calls, and skips safely when
    * the driver thread is busy. */
   struct pipe_context *tc_pctx =
      screen->context_create(screen, NULL, PIPE_CONTEXT_PREFER_THREADED);
   CHECK(tc_pctx != NULL);
   struct threaded_context *tc = threaded_context(tc_pctx);
   struct pipe_context *raw_pipe = threaded_context_unwrap_if_idle(tc_pctx);
   CHECK(raw_pipe == tc->pipe);
   CHECK(agx_is_pipe_context(raw_pipe));
   struct agx_context *tc_agx = agx_context(raw_pipe);

   struct pipe_fence_handle *tc_fence = NULL;
   tc_pctx->flush(tc_pctx, &tc_fence, 0);
   CHECK(tc_fence != NULL);
   CHECK(util_queue_fence_is_signalled(&tc->batch_slots[tc->last].fence));

   /* Submit a batch while TC driver thread is idle, buffer a frontend call in
    * tc->next, then call fence_finish: must reap without flushing tc->next. */
   polls_pending = true;
   struct agx_batch *btc = agx_get_batch(tc_agx);
   submit_dummy_compute(tc_agx, btc);
   CHECK(agx_batch_is_submitted(btc));
   tc_pctx->set_sample_mask(tc_pctx, 0xf);
   CHECK(tc->batch_slots[tc->next].num_total_slots > 0);

   polls_pending = false;
   CHECK(screen->fence_finish(screen, tc_pctx, tc_fence, 0));
   CHECK(BITSET_IS_EMPTY(tc_agx->batches.submitted));
   CHECK(tc->batch_slots[tc->next].num_total_slots > 0);

   /* Simulate a busy TC driver thread by resetting the last-batch fence:
    * threaded_context_unwrap_if_idle() must return NULL and fence_finish()
    * must NOT touch tc->pipe or reap submitted batches. */
   polls_pending = true;
   struct agx_batch *btc_busy = agx_get_batch(tc_agx);
   submit_dummy_compute(tc_agx, btc_busy);
   CHECK(agx_batch_is_submitted(btc_busy));

   util_queue_fence_reset(&tc->batch_slots[tc->last].fence);
   CHECK(threaded_context_unwrap_if_idle(tc_pctx) == NULL);

   polls_pending = false;
   CHECK(screen->fence_finish(screen, tc_pctx, tc_fence, 0));
   CHECK(agx_batch_is_submitted(btc_busy));

   /* Restore idle fence: next fence_finish() reaps cleanly. */
   util_queue_fence_signal(&tc->batch_slots[tc->last].fence);
   CHECK(threaded_context_unwrap_if_idle(tc_pctx) == tc->pipe);
   CHECK(screen->fence_finish(screen, tc_pctx, tc_fence, 0));
   CHECK(BITSET_IS_EMPTY(tc_agx->batches.submitted));

   screen->fence_reference(screen, &tc_fence, NULL);
   tc_pctx->destroy(tc_pctx);
}

int
main(void)
{
   test_geometry_heap_target_size();

   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct agx_device *dev = agx_device(screen);
   dev->ops.submit = submit_ok;
   real_bo_alloc = dev->ops.bo_alloc;
   dev->ops.bo_alloc = maybe_fail_bo_alloc;

   test_fresh_context_first_gs_and_indirect_tess_draws(screen);
   test_geometry_heap_progressive_growth_and_oom(screen);
   test_heap_and_scratch_idle_trim(screen);
   test_idle_batch_retirement_paths(screen);

   dev->ops.bo_alloc = real_bo_alloc;
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   fprintf(stderr, "gallium idle mem: ok\n");
   return 0;
}
