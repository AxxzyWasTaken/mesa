/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* A draw that runs out of GPU memory is lost, and the program goes on
 * (agx_batch_alloc_failed). Tessellation, geometry shaders and the unrolling of
 * primitive restart allocate more than other draws do: a 128 MiB heap and
 * draw descriptors that later parts of the same draw read back.
 *
 * Under the no-op DRM shim, repeat a draw and let the kernel refuse memory from
 * its first allocation on, then from its second, and so on until the draw needs
 * no more. After each one the context has to draw again.
 *
 * usage: asahi-draw-oom <draw>
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "drm-uapi/asahi_drm.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr) do { \
   if (!(expr)) { \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
      exit(1); \
   } \
} while (0)

/* The allocations to grant before the kernel refuses all others. */
static unsigned grants = ~0u;
static bool refused;
static unsigned submits;

int
drmIoctl(int fd, unsigned long request, void *arg)
{
   if (request == DRM_IOCTL_ASAHI_GEM_CREATE && grants != ~0u) {
      if (!grants) {
         refused = true;
         errno = ENOMEM;
         return -1;
      }
      grants--;
   }

   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

   submits += request == DRM_IOCTL_ASAHI_SUBMIT && !ret;
   return ret;
}

static const struct draw_case {
   const char *name;
   bool tess, gs, indirect, restart;
} cases[] = {
   {"tess", .tess = true},
   {"tess-indirect", .tess = true, .indirect = true},
   {"tess-gs", .tess = true, .gs = true},
   {"gs", .gs = true},
   {"gs-indirect", .gs = true, .indirect = true},
   {"gs-restart", .gs = true, .restart = true},
};

static void
store_output(nir_builder *b, gl_varying_slot slot, nir_def *value)
{
   nir_variable *var = nir_create_variable_with_location(
      b->shader, nir_var_shader_out, slot, glsl_vec4_type());
   nir_store_var(b, var, value, 0xf);
}

static struct pipe_shader_state
finish(nir_builder *b)
{
   nir_shader_gather_info(b->shader, b->impl);
   return (struct pipe_shader_state){
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b->shader,
   };
}

static void *
create_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "vs");
   nir_def *x = nir_u2f32(&b, nir_load_vertex_id(&b));
   store_output(&b, VARYING_SLOT_POS,
                nir_vec4(&b, x, x, nir_imm_float(&b, 0), nir_imm_float(&b, 1)));
   store_output(&b, VARYING_SLOT_VAR0, nir_replicate(&b, x, 4));
   struct pipe_shader_state state = finish(&b);
   return pctx->create_vs_state(pctx, &state);
}

static void *
create_tes(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL,
                                                  &agx_nir_options, "tes");
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
   nir_def *coord = nir_load_tess_coord(&b);
   nir_def *pos =
      nir_vec4(&b, nir_channel(&b, coord, 0), nir_channel(&b, coord, 1),
               nir_imm_float(&b, 0), nir_imm_float(&b, 1));
   store_output(&b, VARYING_SLOT_POS, pos);
   store_output(&b, VARYING_SLOT_VAR0, pos);
   struct pipe_shader_state state = finish(&b);
   return pctx->create_tes_state(pctx, &state);
}

/* The number of vertices depends on the input, so the driver has to build an
 * index buffer for the output. */
static void *
create_gs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options, "gs");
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
   nir_variable *var = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_VAR0, glsl_vec4_type());

   nir_def *first = nir_load_array_var_imm(&b, in, 0);
   nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, first, 0), 100.0));
   for (unsigned v = 0; v < 3; ++v) {
      nir_def *value = nir_load_array_var_imm(&b, in, v);
      nir_store_var(&b, pos, value, 0xf);
      nir_store_var(&b, var, value, 0xf);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   nir_pop_if(&b, NULL);
   struct pipe_shader_state state = finish(&b);
   return pctx->create_gs_state(pctx, &state);
}

static void *
create_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs");
   nir_variable *in = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_VAR0, glsl_vec4_type());
   nir_variable *out = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, FRAG_RESULT_DATA0, glsl_vec4_type());
   nir_store_var(&b, out, nir_load_var(&b, in), 0xf);
   struct pipe_shader_state state = finish(&b);
   return pctx->create_fs_state(pctx, &state);
}

static void
draw(struct pipe_context *pctx, const struct draw_case *c,
     struct pipe_resource *args, struct pipe_resource *indices)
{
   const struct pipe_draw_info info = {
      .mode = c->tess      ? MESA_PRIM_PATCHES
              : c->restart ? MESA_PRIM_TRIANGLE_STRIP
                           : MESA_PRIM_TRIANGLES,
      .index_size = c->restart ? 4 : 0,
      .index.resource = c->restart ? indices : NULL,
      .primitive_restart = c->restart,
      .restart_index = ~0u,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias direct = {.count = 6};
   const struct pipe_draw_indirect_info indirect = {
      .buffer = args,
      .draw_count = 1,
      .stride = 16,
   };

   pctx->draw_vbo(pctx, &info, 0, c->indirect ? &indirect : NULL,
                  c->indirect ? NULL : &direct, 1);
}

/* Draw in a new context, as it keeps the heap. Refuse memory after @allowed
 * allocations of the draw. Returns whether the draw wanted more than that. */
static bool
test(struct pipe_screen *screen, const struct draw_case *c, unsigned allowed,
     struct pipe_resource *rt, struct pipe_resource *args,
     struct pipe_resource *indices, bool *saw_unknown_reset)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   const struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .point_size = 1,
      .line_width = 1,
   };
   const struct pipe_blend_state blend = {.max_rt = 0, .rt[0].colormask = 0xf};
   const struct pipe_depth_stencil_alpha_state depth = {0};
   const struct pipe_viewport_state vp = {
      .scale = {32, 32, 0.5},
      .translate = {32, 32, 0.5},
   };
   const struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   void *cso_rast = pctx->create_rasterizer_state(pctx, &rast);
   void *cso_blend = pctx->create_blend_state(pctx, &blend);
   void *cso_depth = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   void *cso_ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   void *vs = create_vs(pctx), *fs = create_fs(pctx);
   void *tes = c->tess ? create_tes(pctx) : NULL;
   void *gs = c->gs ? create_gs(pctx) : NULL;
   CHECK(cso_rast && cso_blend && cso_depth && cso_ve && vs && fs);
   CHECK(!c->tess == !tes && !c->gs == !gs);

   pctx->bind_rasterizer_state(pctx, cso_rast);
   pctx->bind_blend_state(pctx, cso_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->bind_vertex_elements_state(pctx, cso_ve);
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->set_patch_vertices(pctx, 3);
   pctx->set_tess_state(pctx, (float[]){2, 2, 2, 2}, (float[]){2, 2});
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_tes_state(pctx, tes);
   pctx->bind_gs_state(pctx, gs);
   pctx->bind_fs_state(pctx, fs);

   /* The compiler threads allocate too, at any time. */
   util_queue_finish(&agx_screen(screen)->shader_compiler_queue);
   agx_bo_cache_evict_all(agx_device(screen));
   refused = false;
   grants = allowed;
   draw(pctx, c, args, indices);
   pctx->flush(pctx, NULL, 0);
   grants = ~0u;
   const bool wanted_more = refused;

   /* Dropping an OOM batch reports PIPE_UNKNOWN_CONTEXT_RESET while leaving
    * ctx->any_faults clear so non-robust contexts stay usable. */
   CHECK(!p_atomic_read(&agx_context(pctx)->any_faults));
   const enum pipe_reset_status status = pctx->get_device_reset_status(pctx);
   if (!wanted_more) {
      CHECK(status == PIPE_NO_RESET);
   } else {
      CHECK(status == PIPE_NO_RESET || status == PIPE_UNKNOWN_CONTEXT_RESET);
      if (status == PIPE_UNKNOWN_CONTEXT_RESET)
         *saw_unknown_reset = true;
   }

   /* With memory again, the context draws. */
   const unsigned before = submits;
   const uint64_t skipped = agx_context(pctx)->skipped_no_program;
   draw(pctx, c, args, indices);
   struct agx_batch *batch = agx_context(pctx)->batch;
   CHECK(batch && batch->draws && !agx_batch_alloc_failed(batch));
   CHECK(agx_context(pctx)->skipped_no_program == skipped);
   pctx->flush(pctx, NULL, 0);
   CHECK(submits > before);
   CHECK(!p_atomic_read(&agx_context(pctx)->any_faults));
   CHECK(pctx->get_device_reset_status(pctx) == status);

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_tes_state(pctx, NULL);
   pctx->bind_gs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs);
   if (tes)
      pctx->delete_tes_state(pctx, tes);
   if (gs)
      pctx->delete_gs_state(pctx, gs);
   pctx->delete_rasterizer_state(pctx, cso_rast);
   pctx->delete_blend_state(pctx, cso_blend);
   pctx->delete_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->delete_vertex_elements_state(pctx, cso_ve);
   pctx->destroy(pctx);
   return wanted_more;
}

int
main(int argc, char **argv)
{
   CHECK(argc == 2);
   const struct draw_case *c = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      if (!strcmp(argv[1], cases[i].name))
         c = &cases[i];
   }
   CHECK(c);

   setvbuf(stdout, NULL, _IOLBF, 0);
   glsl_type_singleton_init_or_ref();
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   const struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   const uint32_t index_data[6] = {0, 1, 2, ~0u, 3, 4};
   const uint32_t arg_data[4] = {6, 1, 0, 0};
   struct pipe_resource *rt = screen->resource_create(screen, &templ);
   struct pipe_resource *args = pipe_buffer_create(
      screen, PIPE_BIND_COMMAND_ARGS_BUFFER, PIPE_USAGE_DEFAULT, 16);
   struct pipe_resource *indices = pipe_buffer_create(
      screen, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(index_data));
   CHECK(rt && args && indices);
   memcpy(agx_bo_map(agx_resource(args)->bo), arg_data, sizeof(arg_data));
   memcpy(agx_bo_map(agx_resource(indices)->bo), index_data,
          sizeof(index_data));

   unsigned allowed = 0;
   bool saw_unknown_reset = false;
   do {
      printf("%s: %u allocations\n", c->name, allowed);
      CHECK(allowed < 100);
   } while (test(screen, c, allowed++, rt, args, indices, &saw_unknown_reset));

   /* The draw has to have allocated something for this to test anything, and
    * at least one OOM point must drop the batch with PIPE_UNKNOWN_CONTEXT_RESET. */
   CHECK(allowed > 2);
   CHECK(saw_unknown_reset);

   pipe_resource_reference(&rt, NULL);
   pipe_resource_reference(&args, NULL);
   pipe_resource_reference(&indices, NULL);
   screen->destroy(screen);
   glsl_type_singleton_decref();
   return 0;
}
