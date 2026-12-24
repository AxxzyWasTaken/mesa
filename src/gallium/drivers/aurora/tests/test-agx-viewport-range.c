/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Draws in viewports that the hardware cannot take (run under the no-op DRM
 * shim, one run per chip).
 *
 * The state of such a draw has another viewport, and the last vertex stage has
 * to move the positions to match (agx_viewport_transform()). So for each draw
 * that reaches the hardware, look at the viewport in its state, whether its
 * last vertex stage moves the positions, and where to. A draw in which these do
 * not belong together is in the wrong place, also one in an ordinary viewport.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/lib/agx_viewport.h"
#include "compiler/glsl_types.h"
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

/* Report every draw that is wrong, not only the first. */
static unsigned failures, checked, misfits, blit_draws;
static char label[160];

#define EXPECT(cond)                                                           \
   do {                                                                        \
      if (!(cond)) {                                                           \
         printf("FAIL %s: %s (line %d)\n", label, #cond, __LINE__);            \
         failures++;                                                           \
      }                                                                        \
   } while (0)

#define SIZE 64

/* A shader that writes a viewport index writes the last one. */
#define VIEWPORTS 3

struct rect {
   float x, y, width, height;
};

#define ORDINARY {0, 0, SIZE, SIZE}
#define LARGE    {0, 0, 32768, 32768}
#define FAR_LEFT {-16000, 0, 16384, SIZE}
#define FLIPPED  {-3840, 4320, 11520, -6480}

static const struct {
   const char *name;
   struct rect vp[VIEWPORTS];
} viewports[] = {
   {"ordinary", {ORDINARY, ORDINARY, ORDINARY}},
   {"the largest framebuffer", {{0, 0, 16384, 16384}, ORDINARY, ORDINARY}},
   {"large", {LARGE, LARGE, LARGE}},
   {"far left", {FAR_LEFT, FAR_LEFT, FAR_LEFT}},
   {"ordinary again", {ORDINARY, ORDINARY, ORDINARY}},
   {"only the last one is large", {ORDINARY, {0, 0, 1, 1}, LARGE}},
   {"only the first one is large", {LARGE, ORDINARY, ORDINARY}},
   {"upside down", {FLIPPED, FLIPPED, FLIPPED}},
};

/* Those of the next draw, which can be one of a blit. */
static struct pipe_viewport_state current[VIEWPORTS];

static void
write_output(nir_builder *b, unsigned slot, const struct glsl_type *type,
             nir_def *value)
{
   nir_variable *var = nir_create_variable_with_location(
      b->shader, nir_var_shader_out, slot, type);
   nir_store_var(b, var, value, nir_component_mask(value->num_components));
}

static nir_shader *
finish(nir_builder *b)
{
   nir_shader_gather_info(b->shader, b->impl);
   nir_validate_shader(b->shader, "test shader");
   return b->shader;
}

static nir_shader *
build_vs(bool index)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "vs");
   nir_def *x = nir_fmul_imm(&b, nir_u2f32(&b, nir_load_vertex_id(&b)), 0.01);
   nir_def *pos =
      nir_vec4(&b, x, x, nir_imm_float(&b, 0.5), nir_imm_float(&b, 1));
   write_output(&b, VARYING_SLOT_POS, glsl_vec4_type(), pos);
   write_output(&b, VARYING_SLOT_VAR0, glsl_vec4_type(), pos);
   if (index)
      write_output(&b, VARYING_SLOT_VIEWPORT, glsl_int_type(),
                   nir_imm_int(&b, VIEWPORTS - 1));
   return finish(&b);
}

static nir_shader *
build_tes(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL,
                                                  &agx_nir_options, "tes");
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
   nir_def *coord = nir_load_tess_coord(&b);
   nir_def *pos =
      nir_vec4(&b, nir_channel(&b, coord, 0), nir_channel(&b, coord, 1),
               nir_imm_float(&b, 0.5), nir_imm_float(&b, 1));
   write_output(&b, VARYING_SLOT_POS, glsl_vec4_type(), pos);
   write_output(&b, VARYING_SLOT_VAR0, glsl_vec4_type(), pos);
   return finish(&b);
}

static nir_shader *
build_gs(bool index)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options, "gs");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *in = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_POS,
      glsl_array_type(glsl_vec4_type(), 0, 0));
   in->type = glsl_array_type(glsl_vec4_type(), 3, 0);
   nir_variable *pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_variable *var0 = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_VAR0, glsl_vec4_type());
   nir_variable *viewport = NULL;
   if (index)
      viewport = nir_create_variable_with_location(
         b.shader, nir_var_shader_out, VARYING_SLOT_VIEWPORT, glsl_int_type());

   for (unsigned v = 0; v < 3; ++v) {
      nir_def *value = nir_load_array_var_imm(&b, in, v);
      nir_store_var(&b, pos, value, 0xf);
      nir_store_var(&b, var0, value, 0xf);
      if (index)
         nir_store_var(&b, viewport, nir_imm_int(&b, VIEWPORTS - 1), 0x1);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   return finish(&b);
}

static nir_shader *
build_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs");
   nir_variable *var0 = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_VAR0, glsl_vec4_type());
   write_output(&b, FRAG_RESULT_DATA0, glsl_vec4_type(),
                nir_load_var(&b, var0));
   return finish(&b);
}

static const void *
find_address(const struct agx_pool *pool, uint64_t address, size_t size)
{
   util_dynarray_foreach(&pool->bos, struct agx_bo *, bo) {
      const uint64_t base = (*bo)->va->addr;
      if (address >= base && address - base <= (*bo)->size &&
          size <= (*bo)->size - (address - base))
         return (const uint8_t *)agx_bo_map(*bo) + (address - base);
   }
   return NULL;
}

static bool
find_bytes(const struct agx_pool *pool, const void *bytes, size_t size)
{
   util_dynarray_foreach(&pool->bos, struct agx_bo *, bo) {
      const uint8_t *map = agx_bo_map(*bo);
      for (size_t i = 0; i + size <= (*bo)->size; i += 4) {
         if (!memcmp(map + i, bytes, size))
            return true;
      }
   }
   return false;
}

/* Whether the state of a batch has a viewport. All chips take it as six floats
 * in a row, and the depth range tells apart those of this test. */
static bool
state_has_viewport(const struct agx_batch *batch, float tx, float sx, float ty,
                   float sy, const struct pipe_viewport_state *vp)
{
   const bool halfz = batch->ctx->rast->base.clip_halfz;
   const float tz = halfz ? vp->translate[2] : vp->translate[2] - vp->scale[2];
   const float sz = halfz ? vp->scale[2] : vp->scale[2] * 2;
   const float words[6] = {tx, sx, ty, sy, tz, sz};
   return find_bytes(&batch->pool, words, sizeof(words)) ||
          find_bytes(&batch->pipeline_pool, words, sizeof(words));
}

/* Only agx_nir_lower_viewport_remap() needs the address of the root table in
 * the shaders of this test. */
static bool
moves_positions(const struct agx_compiled_shader *shader)
{
   for (unsigned i = 0; i < shader->push_range_count; ++i) {
      if (shader->push[i].table == AGX_SYSVAL_TABLE_ROOT &&
          shader->push[i].offset < sizeof(uint64_t))
         return true;
   }
   return false;
}

static void
check_draw(const struct agx_context *ctx)
{
   const struct agx_batch *batch = ctx->batch;
   const struct agx_compiled_shader *last =
      ctx->gs ? ctx->gs->gs_copy : ctx->vs;
   const unsigned count = last->b.info.nonzero_viewport ? VIEWPORTS : 1;
   struct agx_viewport_remap want[AGX_MAX_VIEWPORTS];
   bool misfit = false;

   for (unsigned i = 0; i < AGX_MAX_VIEWPORTS; ++i) {
      const struct pipe_viewport_state none = {0};
      const struct pipe_viewport_state *vp =
         i < VIEWPORTS ? &current[i] : &none;
      const struct agx_viewport_axis x =
         agx_viewport_transform(vp->translate[0], vp->scale[0]);
      const struct agx_viewport_axis y =
         agx_viewport_transform(vp->translate[1], vp->scale[1]);
      want[i] = agx_viewport_remap(x, y);
      if (i >= count)
         continue;

      EXPECT(state_has_viewport(batch, x.translate, x.scale, y.translate,
                                y.scale, vp));
      if (!agx_viewport_transform_fits(vp->translate[0], vp->scale[0]) ||
          !agx_viewport_transform_fits(vp->translate[1], vp->scale[1])) {
         misfit = true;
         EXPECT(!state_has_viewport(batch, vp->translate[0], vp->scale[0],
                                    vp->translate[1], vp->scale[1], vp));
      }
   }

   /* The root table as the GPU sees it, not only the copy of the CPU. */
   const struct agx_draw_uniforms *root =
      find_address(&batch->pool, batch->uniforms.tables[AGX_SYSVAL_TABLE_ROOT],
                   offsetof(struct agx_draw_uniforms, viewport_remap) + 8);
   EXPECT(moves_positions(last) == misfit);
   EXPECT((batch->uniforms.viewport_remap != 0) == misfit);
   if (misfit) {
      EXPECT(root && root->viewport_remap == batch->uniforms.viewport_remap);
      const void *table = find_address(
         &batch->pool, batch->uniforms.viewport_remap, sizeof(want));
      EXPECT(table && !memcmp(table, want, sizeof(want)));
   }
   checked++;
   misfits += misfit;
}

/* Look at the innermost draws: the driver calls draw_vbo again for each part of
 * a draw that it takes apart. */
static bool nested;
static void (*real_draw_vbo)(struct pipe_context *,
                             const struct pipe_draw_info *, unsigned,
                             const struct pipe_draw_indirect_info *,
                             const struct pipe_draw_start_count_bias *,
                             unsigned);

static void
hook_draw_vbo(struct pipe_context *pctx, const struct pipe_draw_info *info,
              unsigned drawid_offset,
              const struct pipe_draw_indirect_info *indirect,
              const struct pipe_draw_start_count_bias *draws,
              unsigned num_draws)
{
   struct agx_context *ctx = agx_context(pctx);
   const uint64_t skipped = ctx->skipped_no_program;

   nested = false;
   real_draw_vbo(pctx, info, drawid_offset, indirect, draws, num_draws);
   if (!nested) {
      const bool drawn = ctx->batch && ctx->batch->draws &&
                         !ctx->batch->draws_refused &&
                         ctx->skipped_no_program == skipped;
      EXPECT(drawn);
      if (drawn)
         check_draw(ctx);
   }
   nested = true;
}

static void (*real_set_viewport_states)(struct pipe_context *, unsigned,
                                        unsigned,
                                        const struct pipe_viewport_state *);

static void
hook_set_viewport_states(struct pipe_context *pctx, unsigned start,
                         unsigned count, const struct pipe_viewport_state *vp)
{
   CHECK(start + count <= VIEWPORTS);
   memmove(&current[start], vp, count * sizeof(*vp));
   real_set_viewport_states(pctx, start, count, vp);
}

static void
draw(struct pipe_context *pctx, bool patches)
{
   const struct pipe_draw_info info = {
      .mode = patches ? MESA_PRIM_PATCHES : MESA_PRIM_TRIANGLES,
      .instance_count = 1,
      .max_index = ~0u,
   };
   const struct pipe_draw_start_count_bias range = {.count = 9};
   const unsigned before = checked + failures;
   pctx->draw_vbo(pctx, &info, 0, NULL, &range, 1);
   EXPECT(checked + failures > before);
}

struct shaders {
   const char *name;
   void *vs, *tes, *gs;
   bool index;
};

static void
bind_shaders(struct pipe_context *pctx, const struct shaders *s)
{
   pctx->bind_vs_state(pctx, s->vs);
   pctx->bind_tes_state(pctx, s->tes);
   pctx->bind_gs_state(pctx, s->gs);
}

static void
set_viewports(struct pipe_context *pctx, const struct rect vp[VIEWPORTS])
{
   struct pipe_viewport_state states[VIEWPORTS];
   static unsigned nr;
   nr++;
   for (unsigned i = 0; i < VIEWPORTS; ++i) {
      states[i] = (struct pipe_viewport_state){
         .scale = {vp[i].width / 2, vp[i].height / 2,
                   0.5f + (nr * VIEWPORTS + i) / 4096.0f},
         .translate = {vp[i].x + vp[i].width / 2, vp[i].y + vp[i].height / 2,
                       (nr * VIEWPORTS + i) / 8192.0f},
         .swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X,
         .swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y,
         .swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z,
         .swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W,
      };
   }
   pctx->set_viewport_states(pctx, 0, VIEWPORTS, states);
}

static void
set_target(struct pipe_context *pctx, struct pipe_resource *rt)
{
   const struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   pctx->set_framebuffer_state(pctx, &fb);
}

/* Twice as large, so that it is not only a copy. */
static void
blit(struct pipe_context *pctx, struct pipe_resource *dst,
     struct pipe_resource *src)
{
   const struct pipe_blit_info info = {
      .dst = {.resource = dst,
              .format = dst->format,
              .box = {.width = SIZE, .height = SIZE, .depth = 1}},
      .src = {.resource = src,
              .format = src->format,
              .box = {.width = SIZE / 2, .height = SIZE / 2, .depth = 1}},
      .mask = PIPE_MASK_RGBA,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   const unsigned before = checked + failures;
   pctx->blit(pctx, &info);
   blit_draws += checked + failures - before;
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
   struct pipe_screen_config config = {.options = &options,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   const enum agx_chip chip = agx_device(screen)->chip;
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   real_draw_vbo = pctx->draw_vbo;
   pctx->draw_vbo = hook_draw_vbo;
   real_set_viewport_states = pctx->set_viewport_states;
   pctx->set_viewport_states = hook_set_viewport_states;

   const struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .clip_halfz = true,
      .multisample = true,
      .point_size = 1,
      .line_width = 1,
   };
   const struct pipe_blend_state blend = {.rt[0].colormask = PIPE_MASK_RGBA};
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
   pctx->set_sample_mask(pctx, ~0u);
   pctx->set_patch_vertices(pctx, 3);
   pctx->set_tess_state(pctx, (float[]){2, 2, 2, 2}, (float[]){2, 2});

   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt[2];
   for (unsigned i = 0; i < 2; ++i) {
      rt[i] = screen->resource_create(screen, &templ);
      CHECK(rt[i]);
   }
   set_target(pctx, rt[0]);

   struct pipe_shader_state state = {.type = PIPE_SHADER_IR_NIR};
   void *vs[2], *gs[2];
   for (unsigned index = 0; index < 2; ++index) {
      state.ir.nir = build_vs(index);
      vs[index] = pctx->create_vs_state(pctx, &state);
      state.ir.nir = build_gs(index);
      gs[index] = pctx->create_gs_state(pctx, &state);
      CHECK(vs[index] && gs[index]);
   }
   state.ir.nir = build_tes();
   void *tes = pctx->create_tes_state(pctx, &state);
   state.ir.nir = build_fs();
   void *fs = pctx->create_fs_state(pctx, &state);
   CHECK(tes && fs);
   pctx->bind_fs_state(pctx, fs);

   const struct shaders shaders[] = {
      {"vertex shader", vs[0]},
      {"vertex shader with a viewport index", vs[1], .index = true},
      {"vertex shader again", vs[0]},
      {"evaluation shader", vs[0], tes},
      {"geometry shader", vs[0], .gs = gs[0]},
      {"geometry shader with a viewport index", vs[0], .gs = gs[1],
       .index = true},
      {"evaluation and geometry shader", vs[0], tes, gs[0]},
   };

   /* Change the viewports more often than the shaders. */
   for (unsigned flush = 0; flush < 2; ++flush) {
      for (unsigned s = 0; s < ARRAY_SIZE(shaders); ++s) {
         /* The M5 profile does not draw with an index. */
         if (shaders[s].index && agx_chip_g17_m5(chip))
            continue;

         bind_shaders(pctx, &shaders[s]);
         for (unsigned v = 0; v < ARRAY_SIZE(viewports); ++v) {
            set_viewports(pctx, viewports[v].vp);
            for (unsigned i = 0; i < 2; ++i) {
               snprintf(label, sizeof(label), "%s, %s, draw %u%s",
                        shaders[s].name, viewports[v].name, i,
                        flush ? " of its own batch" : "");
               draw(pctx, shaders[s].tes);
               if (flush)
                  pctx->flush(pctx, NULL, 0);
            }
         }
      }
   }

   /* And the shaders more often than the viewports. */
   for (unsigned v = 0; v < ARRAY_SIZE(viewports); ++v) {
      set_viewports(pctx, viewports[v].vp);
      for (unsigned s = 0; s < ARRAY_SIZE(shaders); ++s) {
         if (shaders[s].index && agx_chip_g17_m5(chip))
            continue;

         bind_shaders(pctx, &shaders[s]);
         snprintf(label, sizeof(label), "%s, %s, after a change of the shader",
                  shaders[s].name, viewports[v].name);
         draw(pctx, shaders[s].tes);
      }
   }

   /* And go to another framebuffer and back, whose batch still has the table of
    * its last draw, or have a blit in between, which has a viewport and shaders
    * of its own. */
   static const unsigned far_away[] = {2, 5};
   for (unsigned f = 0; f < ARRAY_SIZE(far_away); ++f) {
      const unsigned v = far_away[f];
      for (unsigned s = 0; s < ARRAY_SIZE(shaders); ++s) {
         if (shaders[s].index && agx_chip_g17_m5(chip))
            continue;

         const struct {
            const char *name;
            unsigned target, viewports;
            bool blit;
         } steps[] = {
            {"at first", 0, v},
            {"in another framebuffer", 1, v},
            {"ordinary in the other one", 1, 0},
            {"ordinary, back in the first", 0, 0},
            {"far, back in the first", 0, v},
            {"after a blit into the framebuffer", 0, v, true},
            {"in the other one, after a blit into the first", 1, v, true},
            {"ordinary after that", 1, 0},
         };
         bind_shaders(pctx, &shaders[s]);
         for (unsigned i = 0; i < ARRAY_SIZE(steps); ++i) {
            snprintf(label, sizeof(label), "%s, %s, %s", shaders[s].name,
                     viewports[v].name, steps[i].name);
            set_target(pctx, rt[steps[i].target]);
            if (i == 0 || steps[i].viewports != steps[i - 1].viewports)
               set_viewports(pctx, viewports[steps[i].viewports].vp);
            if (steps[i].blit)
               blit(pctx, rt[0], rt[1]);
            draw(pctx, shaders[s].tes);
         }
      }
   }
   /* M1 and M2 blit with a compute shader. */
   CHECK(blit_draws ||
         agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_AGX2);

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_tes_state(pctx, NULL);
   pctx->bind_gs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   for (unsigned index = 0; index < 2; ++index) {
      pctx->delete_vs_state(pctx, vs[index]);
      pctx->delete_gs_state(pctx, gs[index]);
   }
   pctx->delete_tes_state(pctx, tes);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_rasterizer_state(pctx, cso_rast);
   pctx->delete_blend_state(pctx, cso_blend);
   pctx->delete_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->delete_vertex_elements_state(pctx, cso_ve);
   pctx->destroy(pctx);
   for (unsigned i = 0; i < 2; ++i)
      pipe_resource_reference(&rt[i], NULL);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   glsl_type_singleton_decref();

   printf("%s: %u draws, %u of them in blits, %u in viewports that do not fit, "
          "%u failures\n",
          agx_chip_name(chip), checked, blit_draws, misfits, failures);
   CHECK(misfits);
   return failures ? 1 : 0;
}
