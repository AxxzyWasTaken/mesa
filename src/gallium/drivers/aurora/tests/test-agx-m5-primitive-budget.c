/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* A render on M5 may hold a limited number of primitives (agx_draw_vbo()).
 * Under the no-op DRM shim, count the primitives of each render. The limit has
 * to hold if the framebuffer changes between the draws, too: the application
 * binds it again, or the driver does because it draws one attachment or one
 * layer at a time.
 *
 * Patches are limited by the geometry heap instead. The GPU does not run, so
 * the test says how much of the heap they took.
 *
 * The draws of a batch go through the compute stages ahead of the tessellated
 * primitives together, unless something needs them in order.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "draw/draw_context.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_prim.h"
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

/*
 * Shaders
 */
static const struct pipe_shader_state *
finish(nir_builder *b, struct pipe_shader_state *state)
{
   nir_shader_gather_info(b->shader, b->impl);
   nir_validate_shader(b->shader, "test shader");
   *state = (struct pipe_shader_state){
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b->shader,
   };
   return state;
}

static nir_variable *
output(nir_builder *b, unsigned slot)
{
   return nir_create_variable_with_location(b->shader, nir_var_shader_out, slot,
                                            glsl_vec4_type());
}

static void *
create_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "vs");
   nir_def *x = nir_fmul_imm(&b, nir_u2f32(&b, nir_load_vertex_id(&b)), 0.01);
   nir_store_var(&b, output(&b, VARYING_SLOT_POS),
                 nir_vec4(&b, x, x, nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
                 0xf);
   struct pipe_shader_state state;
   return pctx->create_vs_state(pctx, finish(&b, &state));
}

/* A triangle for each patch, with one more output if the slot is not that of
 * the position */
static void *
create_tes(struct pipe_context *pctx, unsigned slot)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL,
                                                  &agx_nir_options, "tes");
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
   nir_def *coord = nir_load_tess_coord(&b);
   nir_store_var(
      &b, output(&b, VARYING_SLOT_POS),
      nir_vec4(&b, nir_channel(&b, coord, 0), nir_channel(&b, coord, 1),
               nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
      0xf);
   if (slot == VARYING_SLOT_PSIZ) {
      nir_store_var(&b,
                    nir_create_variable_with_location(
                       b.shader, nir_var_shader_out, slot, glsl_float_type()),
                    nir_imm_float(&b, 2), 0x1);
   } else if (slot != VARYING_SLOT_POS) {
      nir_store_var(&b,
                    nir_create_variable_with_location(
                       b.shader, nir_var_shader_out, slot, glsl_int_type()),
                    nir_imm_int(&b, 1), 0x1);
   }
   struct pipe_shader_state state;
   return pctx->create_tes_state(pctx, finish(&b, &state));
}

/* Two triangles for each triangle */
static void *
create_gs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options, "gs");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 4;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   nir_variable *pos = output(&b, VARYING_SLOT_POS);
   for (unsigned v = 0; v < 4; ++v) {
      nir_store_var(&b, pos, nir_imm_vec4(&b, v & 1, v >> 1, 0, 1), 0xf);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   struct pipe_shader_state state;
   return pctx->create_gs_state(pctx, finish(&b, &state));
}

static void *
create_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs");
   for (unsigned i = 0; i < 2; ++i)
      nir_store_var(&b, output(&b, FRAG_RESULT_DATA0 + i),
                    nir_imm_vec4(&b, 0, 1, 0, 1), 0xf);
   struct pipe_shader_state state;
   return pctx->create_fs_state(pctx, finish(&b, &state));
}

/*
 * Watch the draws that reach the hardware, which are the innermost ones: the
 * driver calls draw_vbo again for each part of a draw that it takes apart.
 */
static void (*real_draw_vbo)(struct pipe_context *,
                             const struct pipe_draw_info *, unsigned,
                             const struct pipe_draw_indirect_info *,
                             const struct pipe_draw_start_count_bias *,
                             unsigned);
static bool nested;

static struct {
   uint64_t seq, prims;
} renders[32];
static unsigned num_renders;

/* Bytes of the geometry heap that a patch takes */
static uint32_t patch_heap_B;

static void
hook_draw_vbo(struct pipe_context *pctx, const struct pipe_draw_info *info,
              unsigned drawid_offset,
              const struct pipe_draw_indirect_info *indirect,
              const struct pipe_draw_start_count_bias *draws,
              unsigned num_draws)
{
   nested = false;
   real_draw_vbo(pctx, info, drawid_offset, indirect, draws, num_draws);

   if (!nested) {
      const struct agx_batch *batch = agx_context(pctx)->batch;
      CHECK(batch && batch->draws && !batch->draws_refused &&
            !batch->native_rejected);

      unsigned r = 0;
      while (r < num_renders && renders[r].seq != batch->seq)
         r++;
      if (r == num_renders) {
         CHECK(num_renders < ARRAY_SIZE(renders));
         renders[num_renders++].seq = batch->seq;
      }

      if (indirect) {
         /* The output of the tessellation stage */
         CHECK(batch->heap_cpu && batch->tess_heap.patches);
         batch->heap_cpu->bottom = MIN2(
            batch->tess_heap.patches * patch_heap_B / POLY_HEAP_UNIT_B,
            UINT32_MAX);
      } else {
         renders[r].prims +=
            (uint64_t)u_decomposed_prims_for_vertices(info->mode,
                                                      draws->count) *
            info->instance_count;
      }
   }
   nested = true;
}

/* A number of equal draws, and how many renders they need */
struct draws {
   struct pipe_draw_info info;
   unsigned count, num, renders;
   uint64_t limit;
};

/* 100,000 triangles each */
static const struct draws plain = {
   .info = {.mode = MESA_PRIM_TRIANGLES, .instance_count = 4},
   .count = 3 * 25000,
   .num = 12,
   .renders = 3,
   .limit = AGX_G17G_RENDER_PRIMS_PLAIN,
};

/* 12,000 triangles each, from the geometry shader */
static const struct draws geometry = {
   .info = {.mode = MESA_PRIM_TRIANGLES, .instance_count = 1},
   .count = 3 * 6000,
   .num = 4,
   .renders = 2,
   .limit = AGX_G17G_RENDER_PRIMS,
};

/* Draw to num_fbs framebuffers in turn. The driver takes a draw apart into
 * passes, which go to different renders. */
static bool
test(struct pipe_context *pctx, const char *name, const struct draws *d,
     const struct pipe_framebuffer_state *fbs, unsigned num_fbs, bool rebind,
     unsigned passes)
{
   memset(renders, 0, sizeof(renders));
   num_renders = 0;

   for (unsigned i = 0; i < d->num * num_fbs; ++i) {
      const struct pipe_draw_start_count_bias draw = {.count = d->count};
      if (!i || rebind)
         pctx->set_framebuffer_state(pctx, &fbs[i % num_fbs]);
      pctx->draw_vbo(pctx, &d->info, 0, NULL, &draw, 1);
   }
   pctx->flush(pctx, NULL, 0);

   uint64_t most = 0;
   for (unsigned r = 0; r < num_renders; ++r)
      most = MAX2(most, renders[r].prims);

   const unsigned expected = d->renders * num_fbs * passes;
   const bool ok = num_renders == expected && most <= d->limit;
   printf("%s: %s: %u renders of %u, at most %llu primitives of %llu\n",
          ok ? "ok" : "FAIL", name, num_renders, expected,
          (unsigned long long)most, (unsigned long long)d->limit);
   return ok;
}

/* Draw patches that take used_B of the heap each, and wait for them. */
static bool
test_patches(struct pipe_context *pctx, const char *name, unsigned draws,
             unsigned patches, unsigned instances, uint32_t used_B,
             unsigned expected)
{
   num_renders = 0;
   patch_heap_B = used_B;

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_PATCHES,
      .instance_count = instances,
   };
   const struct pipe_draw_start_count_bias draw = {.count = patches * 3};
   for (unsigned i = 0; i < draws; ++i)
      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
   agx_sync_all(agx_context(pctx), "test");

   const bool ok = num_renders == expected;
   printf("%s: %s: %u renders of %u\n", ok ? "ok" : "FAIL", name, num_renders,
          expected);
   return ok;
}

static bool
expect(const char *name, uint32_t value, uint32_t expected)
{
   const bool ok = value == expected;
   printf("%s: %s: %u of %u\n", ok ? "ok" : "FAIL", name, value, expected);
   return ok;
}

static bool
test_tessellation(struct pipe_context *pctx, struct pipe_screen *screen,
                  void **tes)
{
   struct agx_context *ctx = agx_context(pctx);
   const uint64_t ram_B = agx_device(screen)->total_ram_B;
   const uint32_t start_B = 128u << 20;
   const bool can_grow = agx_geometry_heap_max_size_B(ram_B) > start_B;
   CHECK(agx_geometry_heap_target_size(ram_B, ctx->heap_size_B, 0) == start_B);

   /* A patch may take two triangles for each of 65 * 65 points, and the driver
    * expects that of a new program: room for 992 patches. */
   pctx->set_tess_state(pctx, (float[]){64, 64, 64, 64}, (float[]){64, 64});
   pctx->bind_tes_state(pctx, tes[0]);
   bool ok = test_patches(pctx, "a new program", 5, 400, 1, 2048, 3);

   /* With four times 2 KiB each, there is room for 16384. */
   ok &= test_patches(pctx, "a known program", 5, 400, 1, 2048, 1);
   ok &= test_patches(pctx, "instances", 1, 400, 40, 2048, 1);

   /* The heap grows if that is not enough. */
   ok &= test_patches(pctx, "a large draw", 1, 40000, 1, 2048, 3);
   ok &= expect("heap size", ctx->heap_size_B, can_grow ? 2 * start_B : start_B);
   ok &= test_patches(pctx, "a large draw again", 1, 40000, 1, 2048,
                      can_grow ? 2 : 3);

   /* Small patches may be followed by larger ones again. */
   ok &= test_patches(pctx, "small patches", 1, 400, 1, 16, 1);
   ok &= expect("bytes for a patch", ctx->tess_heap.patch_B, 8192 - 8192 / 8);

   /* A heap that overflowed says only that it was too small. */
   ok &= test_patches(pctx, "larger patches than expected", 1, 16000, 1, 65536,
                      1);
   ok &= expect("bytes for a patch", ctx->tess_heap.patch_B, 0);

   /* What the patches of one program take says nothing about another's. */
   ok &= test_patches(pctx, "small patches again", 1, 400, 1, 16, 1);
   ok &= expect("bytes for a patch", ctx->tess_heap.patch_B, 512);
   const uint32_t size_B =
      agx_geometry_heap_target_size(ram_B, ctx->heap_size_B, 0);
   pctx->bind_tes_state(pctx, tes[1]);
   ok &= test_patches(pctx, "another program", 1, 4000, 1, 16,
                      DIV_ROUND_UP(4000, size_B / (start_B / 992)));

   /* Without a control shader the default levels bound it: 512 bytes at level
    * 1. */
   pctx->set_tess_state(pctx, (float[]){1, 1, 1, 1}, (float[]){1, 1});
   ctx->tess_heap.patch_B = 0;
   ok &= test_patches(pctx, "low levels", 2, 80000, 1, 16, 1);

   pctx->bind_tes_state(pctx, NULL);
   return ok;
}

static unsigned
held_launches(const struct agx_batch *batch)
{
   unsigned n = 0;
   for (unsigned i = 0; i < AGX_TESS_STAGES; ++i)
      n += util_dynarray_num_elements(&batch->m5_tess.launches[i],
                                      struct agx_m5_launch);
   return n;
}

static unsigned
num_dispatches(const struct agx_batch *batch)
{
   return util_dynarray_num_elements(&batch->cdm_dispatch,
                                     struct agx_cdm_dispatch);
}

/* Whether the dispatches from the first one on are those of draws that went
 * through the stages together: the vertex shaders, the control shaders and the
 * counts of all the draws, one sum, and the tessellation. Those of a stage run
 * beside each other, and the next stage waits for them. */
static bool
stages_together(const struct agx_batch *batch, unsigned first, unsigned draws)
{
   const struct agx_cdm_dispatch *d = batch->cdm_dispatch.data;
   if (num_dispatches(batch) != first + 4 * draws + 1)
      return false;

   for (unsigned i = first, stage = 0; stage < 5; ++stage) {
      const unsigned launches = stage == 3 ? 1 : draws;

      for (unsigned l = 0; l < launches; ++l, ++i) {
         if (!d[i].overlap || d[i].overlap_end != (l + 1 == launches) ||
             d[i].joined != (i != 0))
            return false;
      }
   }
   return true;
}

static bool
test_stages(struct pipe_context *pctx, void *tes)
{
   struct agx_context *ctx = agx_context(pctx);
   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_PATCHES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 12};
   bool ok = true;

   num_renders = 0;
   patch_heap_B = 512;
   pctx->bind_tes_state(pctx, tes);

   for (unsigned i = 0; i < 5; ++i)
      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
   struct agx_batch *batch = ctx->batch;
   ok &= expect("launches kept back", held_launches(batch), 4 * 5);
   ok &= expect("bytes of dispatches", batch->cdm_dispatch.size, 0);

   agx_m5_flush_tess(batch);
   ok &= expect("launches kept back", held_launches(batch), 0);
   ok &= expect("stages together", stages_together(batch, 0, 5), true);

   /* A single draw goes the same way. */
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
   agx_m5_flush_tess(batch);
   ok &= expect("one more draw", stages_together(batch, 4 * 5 + 1, 1), true);

   /* The counters are not atomic: a draw that is counted comes after the ones
    * before it, stage by stage. */
   struct pipe_query *q =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(q);
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
   ok &= expect("launches kept back", held_launches(batch), 4);
   pctx->begin_query(pctx, q);
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
   pctx->end_query(pctx, q);
   ok &= expect("still one batch", ctx->batch == batch, true);
   ok &= expect("launches kept back", held_launches(batch), 0);

   const unsigned first = 4 * 5 + 1 + 5;
   const struct agx_cdm_dispatch *d = batch->cdm_dispatch.data;
   ok &= expect("dispatches", num_dispatches(batch), first + 5 + 5);
   for (unsigned i = 0; i < 5; ++i)
      ok &= expect("in order", d[first + 5 + i].overlap, false);

   agx_sync_all(ctx, "test");
   ok &= expect("renders", num_renders, 1);
   pctx->destroy_query(pctx, q);

   /* One launch sums a limited number of draws. */
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
   batch = ctx->batch;
   const uint64_t params =
      *util_dynarray_element(&batch->m5_tess.params, uint64_t, 0);
   for (unsigned i = 0; i < AGX_M5_TESS_PREFIX_SUMS; ++i)
      util_dynarray_append(&batch->m5_tess.params, params);
   agx_m5_flush_tess(batch);
   ok &= expect("dispatches with two sums", num_dispatches(batch), 4 + 2);
   agx_sync_all(ctx, "test");

   /* Nothing of a dropped batch is launched. */
   for (unsigned i = 0; i < 2; ++i)
      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
   batch = ctx->batch;
   ok &= expect("launches kept back", held_launches(batch), 4 * 2);
   batch->native_rejected = true;
   agx_m5_flush_tess(batch);
   ok &= expect("launches kept back", held_launches(batch), 0);
   ok &= expect("dispatches", num_dispatches(batch), 0);
   agx_sync_all(ctx, "test");

   pctx->bind_tes_state(pctx, NULL);
   return ok;
}

/* The draws that the GPU does not tessellate yet stay with the CPU. */
static bool
test_cpu_draws(struct pipe_context *pctx, void *tes,
               const struct pipe_framebuffer_state *single,
               const struct pipe_framebuffer_state *layered)
{
   struct agx_context *ctx = agx_context(pctx);
   const bool no_cpu = !draw_get_option_use_llvm();
   void *tes_layer = create_tes(pctx, VARYING_SLOT_LAYER);
   void *tes_viewport = create_tes(pctx, VARYING_SLOT_VIEWPORT);
   void *tes_size = create_tes(pctx, VARYING_SLOT_PSIZ);
   CHECK(tes_layer && tes_viewport && tes_size);

   pctx->set_framebuffer_state(pctx, layered);
   pctx->bind_tes_state(pctx, tes);
   bool ok = expect("layered framebuffer", agx_m5_gpu_tess(ctx), true);
   pctx->bind_tes_state(pctx, tes_layer);
   ok &= expect("selected layer", agx_m5_gpu_tess(ctx), no_cpu);
   pctx->set_framebuffer_state(pctx, single);
   ok &= expect("only one layer", agx_m5_gpu_tess(ctx), true);
   pctx->bind_tes_state(pctx, tes_viewport);
   ok &= expect("selected viewport", agx_m5_gpu_tess(ctx), no_cpu);

   struct pipe_rasterizer_state rast = ctx->rast->base;
   void *old = ctx->rast;
   rast.fill_front = rast.fill_back = PIPE_POLYGON_MODE_POINT;
   rast.point_size_per_vertex = true;
   void *corners = pctx->create_rasterizer_state(pctx, &rast);
   rast.rasterizer_discard = true;
   void *discard = pctx->create_rasterizer_state(pctx, &rast);
   CHECK(corners && discard);

   pctx->bind_rasterizer_state(pctx, corners);
   pctx->bind_tes_state(pctx, tes);
   ok &= expect("corners of one size", agx_m5_gpu_tess(ctx), true);
   pctx->bind_tes_state(pctx, tes_size);
   ok &= expect("corners of their own sizes", agx_m5_gpu_tess(ctx), no_cpu);
   pctx->bind_rasterizer_state(pctx, discard);
   ok &= expect("discarded", agx_m5_gpu_tess(ctx), true);

   pctx->bind_rasterizer_state(pctx, old);
   pctx->bind_tes_state(pctx, NULL);
   pctx->delete_rasterizer_state(pctx, corners);
   pctx->delete_rasterizer_state(pctx, discard);
   pctx->delete_tes_state(pctx, tes_layer);
   pctx->delete_tes_state(pctx, tes_viewport);
   pctx->delete_tes_state(pctx, tes_size);
   return ok;
}

static struct pipe_resource *
create_target(struct pipe_screen *screen, unsigned samples, unsigned layers)
{
   const struct pipe_resource templ = {
      .target = layers > 1 ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = layers,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &templ);
   CHECK(rt);
   return rt;
}

static struct pipe_framebuffer_state
framebuffer(struct pipe_resource **rt, unsigned count)
{
   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = rt[0]->array_size,
      .nr_cbufs = count,
   };
   for (unsigned i = 0; i < count; ++i) {
      fb.cbufs[i] = (struct pipe_surface){
         .texture = rt[i],
         .format = rt[i]->format,
         .last_layer = rt[i]->array_size - 1,
      };
   }
   return fb;
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   glsl_type_singleton_init_or_ref();

   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen && agx_chip_g17_m5(agx_device(screen)->chip));
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   real_draw_vbo = pctx->draw_vbo;
   pctx->draw_vbo = hook_draw_vbo;

   const struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .multisample = true,
      .point_size = 1,
      .line_width = 1,
   };
   const struct pipe_blend_state blend = {
      .independent_blend_enable = true,
      .max_rt = 1,
      .rt[0].colormask = 0xf,
      .rt[1].colormask = 0xf,
   };
   const struct pipe_depth_stencil_alpha_state depth = {0};
   void *cso_rast = pctx->create_rasterizer_state(pctx, &rast);
   void *cso_blend = pctx->create_blend_state(pctx, &blend);
   void *cso_depth = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   void *cso_ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   CHECK(cso_rast && cso_blend && cso_depth && cso_ve);
   pctx->bind_rasterizer_state(pctx, cso_rast);
   pctx->bind_blend_state(pctx, cso_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->bind_vertex_elements_state(pctx, cso_ve);
   const struct pipe_viewport_state vp = {
      .scale = {32, 32, 0.5},
      .translate = {32, 32, 0.5},
   };
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->set_patch_vertices(pctx, 3);
   pctx->set_tess_state(pctx, (float[]){1, 1, 1, 1}, (float[]){1, 1});

   void *vs = create_vs(pctx), *gs = create_gs(pctx), *fs = create_fs(pctx);
   void *tes[2] = {create_tes(pctx, VARYING_SLOT_POS),
                   create_tes(pctx, VARYING_SLOT_POS)};
   CHECK(vs && gs && fs && tes[0] && tes[1]);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);

   struct pipe_resource *rt[] = {
      create_target(screen, 0, 1), create_target(screen, 0, 1),
      create_target(screen, 4, 1), create_target(screen, 4, 1),
      create_target(screen, 0, 2),
   };
   const struct pipe_framebuffer_state single[] = {
      framebuffer(&rt[0], 1),
      framebuffer(&rt[1], 1),
   };
   const struct pipe_framebuffer_state multisample = framebuffer(&rt[2], 2);
   const struct pipe_framebuffer_state layered = framebuffer(&rt[4], 1);

   bool ok = test(pctx, "one framebuffer", &plain, single, 1, false, 1);
   ok &= test(pctx, "bound again", &plain, single, 1, true, 1);
   ok &= test(pctx, "two framebuffers in turn", &plain, single, 2, true, 1);
   ok &= test(pctx, "one attachment at a time", &plain, &multisample, 1, false,
              2);
   ok &= test(pctx, "one layer at a time", &plain, &layered, 1, false, 1);

   pctx->bind_gs_state(pctx, gs);
   ok &= test(pctx, "geometry shader", &geometry, single, 1, true, 1);
   pctx->bind_gs_state(pctx, NULL);

   /* The driver adds the control shader. */
   ok &= test_tessellation(pctx, screen, tes);
   ok &= test_stages(pctx, tes[0]);
   ok &= test_cpu_draws(pctx, tes[0], &single[0], &layered);

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_tes_state(pctx, tes[0]);
   pctx->delete_tes_state(pctx, tes[1]);
   pctx->delete_gs_state(pctx, gs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_rasterizer_state(pctx, cso_rast);
   pctx->delete_blend_state(pctx, cso_blend);
   pctx->delete_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->delete_vertex_elements_state(pctx, cso_ve);
   pctx->destroy(pctx);
   for (unsigned i = 0; i < ARRAY_SIZE(rt); ++i)
      pipe_resource_reference(&rt[i], NULL);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   glsl_type_singleton_decref();
   return ok ? 0 : 1;
}
