/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* After tessellation, gl_PrimitiveID in a fragment shader is the index of the
 * patch in its instance. The hardware can only count the primitives that the
 * patches are split into, so the last vertex stage has to export the index.
 *
 * Under the no-op DRM shim, draw patches through every path the driver has and
 * check what the program in front of the fragment shader exports: the evaluation
 * shader as a hardware vertex shader, a geometry shader the driver adds, one of
 * the application, and on M5 the draw module, whose vertices hold the values.
 * The GPU does not run, so evaluate the lowered evaluation shader for the value
 * that it exports.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/vulkan/tests/hk_nir_eval_test.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "util/driconf.h"
#include "util/u_dynarray.h"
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

/* Report every case that fails, not only the first. */
static unsigned failures;
static char label[160];

#define EXPECT(expr) do { \
   if (!(expr)) { \
      printf("FAIL: %s: %s (line %d)\n", label, #expr, __LINE__); \
      failures++; \
   } \
} while (0)

static const struct tess_mode {
   const char *name;
   enum tess_primitive_mode mode;
   bool points;
} modes[] = {
   {"triangles", TESS_PRIMITIVE_TRIANGLES, false},
   {"quads", TESS_PRIMITIVE_QUADS, false},
   {"isolines", TESS_PRIMITIVE_ISOLINES, false},
   {"points", TESS_PRIMITIVE_TRIANGLES, true},
};

static const struct fs_reads {
   const char *name;
   bool id, varyings;
} fs_reads[] = {
   {"no ID", false, true},
   {"ID", true, false},
   {"ID and varyings", true, true},
   /* The same shaders again: the exports follow the fragment shader back. */
   {"no ID again", false, true},
};

/* The application's geometry shader adds this to the patch index. */
#define GS_ID_BASE 100

/*
 * Shaders. Varying 0 is smooth. Varying 1 is flat and has the ID that the
 * evaluation shader itself reads.
 */
static void
write_varyings(nir_builder *b, nir_def *pos, nir_def *smooth, nir_def *flat)
{
   nir_variable *var = nir_create_variable_with_location(
      b->shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_store_var(b, var, pos, 0xf);
   var = nir_create_variable_with_location(b->shader, nir_var_shader_out,
                                           VARYING_SLOT_VAR0, glsl_vec4_type());
   nir_store_var(b, var, smooth, 0xf);
   var = nir_create_variable_with_location(b->shader, nir_var_shader_out,
                                           VARYING_SLOT_VAR1, glsl_uvec4_type());
   var->data.interpolation = INTERP_MODE_FLAT;
   nir_store_var(b, var, nir_replicate(b, flat, 4), 0xf);
}

static nir_shader *
finish(nir_builder *b)
{
   nir_shader_gather_info(b->shader, b->impl);
   nir_validate_shader(b->shader, "test shader");
   return b->shader;
}

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "vs");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_fmul_imm(&b, nir_u2f32(&b, id), 0.01);
   write_varyings(&b, nir_vec4(&b, x, x, nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
                  nir_replicate(&b, x, 4), id);
   return finish(&b);
}

static nir_shader *
build_tes(const struct tess_mode *mode)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL,
                                                  &agx_nir_options, "tes");
   b.shader->info.tess._primitive_mode = mode->mode;
   b.shader->info.tess.point_mode = mode->points;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
   nir_def *coord = nir_load_tess_coord(&b);
   nir_def *pos = nir_vec4(&b, nir_channel(&b, coord, 0),
                           nir_channel(&b, coord, 1), nir_imm_float(&b, 0),
                           nir_imm_float(&b, 1));
   write_varyings(&b, pos, pos, nir_load_primitive_id(&b));
   return finish(&b);
}

static nir_shader *
build_gs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options, "gs");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   static const gl_varying_slot slots[3] = {
      VARYING_SLOT_POS, VARYING_SLOT_VAR0, VARYING_SLOT_VAR1,
   };
   nir_variable *in[3];
   for (unsigned i = 0; i < 3; ++i) {
      const struct glsl_type *type = i == 2 ? glsl_uvec4_type() : glsl_vec4_type();
      in[i] = nir_create_variable_with_location(
         b.shader, nir_var_shader_in, slots[i], glsl_array_type(type, 0, 0));
      in[i]->type = glsl_array_type(type, 3, 0);
   }
   in[2]->data.interpolation = INTERP_MODE_FLAT;
   nir_variable *pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_variable *smooth = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_VAR0, glsl_vec4_type());
   nir_variable *flat = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_VAR1, glsl_uvec4_type());
   flat->data.interpolation = INTERP_MODE_FLAT;
   /* The last output, like the one that the draw module adds to the evaluation
    * shader if there is no geometry shader. */
   nir_variable *id = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_PRIMITIVE_ID, glsl_int_type());

   /* The evaluation shader writes 1 to the last component of varying 0, and the
    * ID to varying 1: each vertex has to come from the patch of this triangle. */
   nir_def *prim = nir_load_primitive_id(&b);
   nir_def *value = nir_iadd_imm(&b, prim, GS_ID_BASE);
   for (unsigned v = 0; v < 3; ++v) {
      nir_def *var0 = nir_load_array_var_imm(&b, in[1], v);
      nir_def *var1 = nir_load_array_var_imm(&b, in[2], v);
      nir_def *ok = nir_iand(&b, nir_feq_imm(&b, nir_channel(&b, var0, 3), 1.0),
                             nir_ieq(&b, nir_channel(&b, var1, 0), prim));
      nir_store_var(&b, pos, nir_load_array_var_imm(&b, in[0], v), 0xf);
      nir_store_var(&b, smooth, var0, 0xf);
      nir_store_var(&b, flat,
                    nir_replicate(&b, nir_bcsel(&b, ok, value, nir_imm_int(&b, 0)), 4),
                    0xf);
      nir_store_var(&b, id, value, 0x1);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   return finish(&b);
}

/* With a second output, one of the two is a constant. */
static nir_shader *
build_fs(const struct fs_reads *reads, unsigned outputs, unsigned output)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs");
   nir_def *value = nir_imm_vec4(&b, 0, 0, 0, 1);

   if (reads->id) {
      nir_variable *id = nir_create_variable_with_location(
         b.shader, nir_var_shader_in, VARYING_SLOT_PRIMITIVE_ID,
         glsl_int_type());
      id->data.interpolation = INTERP_MODE_FLAT;
      value = nir_fadd(&b, value,
                       nir_replicate(&b, nir_u2f32(&b, nir_load_var(&b, id)), 4));
   }
   if (reads->varyings) {
      nir_variable *smooth = nir_create_variable_with_location(
         b.shader, nir_var_shader_in, VARYING_SLOT_VAR0, glsl_vec4_type());
      nir_variable *flat = nir_create_variable_with_location(
         b.shader, nir_var_shader_in, VARYING_SLOT_VAR1, glsl_uvec4_type());
      flat->data.interpolation = INTERP_MODE_FLAT;
      value = nir_fadd(&b, value, nir_load_var(&b, smooth));
      value = nir_fadd(&b, value, nir_u2f32(&b, nir_load_var(&b, flat)));
   }

   for (unsigned i = 0; i < outputs; ++i) {
      nir_variable *out = nir_create_variable_with_location(
         b.shader, nir_var_shader_out, FRAG_RESULT_DATA0 + i, glsl_vec4_type());
      nir_store_var(&b, out, i == output ? value : nir_imm_vec4(&b, 0, 1, 0, 1),
                    0xf);
   }
   return finish(&b);
}

/*
 * Watch the draws that reach the hardware, which are the innermost ones: the
 * driver calls draw_vbo again for each part of a draw that it takes apart.
 */
struct leaf {
   bool in_tess, swtnl, split_mrt;
   unsigned rt, first_patch;

   /* The program ahead of the fragment shader */
   bool gs, drawn, writes_id, hw_id;
   unsigned id_components, id_index, var_index[2], user_words;
   uint32_t counts;
};

static struct leaf leaves[256];
static unsigned leaf_count;
static bool nested;

/* The vertices of the draw module: for each primitive the ID, and varying 1 of
 * its last vertex. */
struct prim_ids {
   uint32_t id, varying;
};
static struct util_dynarray cpu_prims;
static bool cpu_layout_ok;
static const struct fs_reads *cur_reads;

static void (*real_draw_vbo)(struct pipe_context *,
                             const struct pipe_draw_info *, unsigned,
                             const struct pipe_draw_indirect_info *,
                             const struct pipe_draw_start_count_bias *,
                             unsigned);
static void *(*real_create_gs)(struct pipe_context *,
                               const struct pipe_shader_state *);

static void
read_cpu_vertices(struct agx_context *ctx, const struct pipe_draw_info *info,
                  const struct pipe_draw_start_count_bias *draw)
{
   const unsigned per_prim = mesa_vertices_per_prim(info->mode);
   const unsigned nr = 1 + cur_reads->id + 2 * cur_reads->varyings +
                       (info->mode == MESA_PRIM_POINTS);
   if (ctx->attributes->num_attribs != nr) {
      cpu_layout_ok = false;
      return;
   }
   if (!cur_reads->id)
      return;

   /* Position, the ID, varying 0 and varying 1 are a vec4 each. */
   const struct pipe_vertex_buffer *vb = &ctx->vertex_buffers[0];
   const uint8_t *vertices =
      (uint8_t *)agx_bo_map(agx_resource(vb->buffer.resource)->bo) +
      vb->buffer_offset;
   const uint32_t *indices =
      (uint32_t *)agx_bo_map(agx_resource(info->index.resource)->bo) +
      draw->start;
   const unsigned stride = ctx->attributes->pipe[0].src_stride;

   CHECK(info->index_size == 4);
   for (unsigned i = 0; i + per_prim <= draw->count; i += per_prim) {
      struct prim_ids prim = {0};
      for (unsigned v = 0; v < per_prim; ++v) {
         const uint32_t *words =
            (const uint32_t *)(vertices + (size_t)indices[i + v] * stride);
         cpu_layout_ok &= !v || words[4] == prim.id;
         prim = (struct prim_ids){
            .id = words[4],
            .varying = cur_reads->varyings ? words[12] : 0,
         };
      }
      util_dynarray_append(&cpu_prims, prim);
   }
}

static void
hook_draw_vbo(struct pipe_context *pctx, const struct pipe_draw_info *info,
              unsigned drawid_offset,
              const struct pipe_draw_indirect_info *indirect,
              const struct pipe_draw_start_count_bias *draws,
              unsigned num_draws)
{
   struct agx_context *ctx = agx_context(pctx);
   if (ctx->swtnl_inner && !ctx->g17g_mrt_split)
      read_cpu_vertices(ctx, info, draws);

   const uint64_t skipped = ctx->skipped_no_program;
   nested = false;
   real_draw_vbo(pctx, info, drawid_offset, indirect, draws, num_draws);

   if (!nested && leaf_count < ARRAY_SIZE(leaves)) {
      const struct agx_batch *batch = ctx->batch;
      const struct agx_compiled_shader *last =
         ctx->gs ? ctx->gs->gs_copy : ctx->vs;
      struct leaf *leaf = &leaves[leaf_count++];
      *leaf = (struct leaf){
         .in_tess = ctx->in_tess,
         .swtnl = ctx->swtnl_inner,
         .split_mrt = ctx->g17g_mrt_split,
         .rt = ctx->g17g_mrt_rt,
         .first_patch = ctx->tess_split.first_patch,
         .gs = ctx->gs != NULL,
         .drawn = batch && batch->draws && !batch->draws_refused &&
                  ctx->skipped_no_program == skipped,
      };
      if (batch && last) {
         const unsigned *slots = batch->linked_varyings.slots;
         leaf->writes_id = last->uvs.written & VARYING_BIT_PRIMITIVE_ID;
         leaf->id_components = last->uvs.components[VARYING_SLOT_PRIMITIVE_ID];
         leaf->hw_id = batch->generate_primitive_id;
         leaf->id_index = slots[VARYING_SLOT_PRIMITIVE_ID];
         leaf->var_index[0] = slots[VARYING_SLOT_VAR0];
         leaf->var_index[1] = slots[VARYING_SLOT_VAR1];
         leaf->user_words = last->uvs.user_size;
         leaf->counts = batch->linked_varyings.counts_32.opaque[0];
      }
   }
   nested = true;
}

/* The geometry shaders that the driver adds. */
static struct {
   unsigned count;
   bool reads_id, writes_id;
} added_gs;

static void *
hook_create_gs(struct pipe_context *pctx, const struct pipe_shader_state *state)
{
   nir_shader *nir = state->ir.nir;
   added_gs.count++;
   added_gs.reads_id = false;
   added_gs.writes_id = nir_find_variable_with_location(
      nir, nir_var_shader_out, VARYING_SLOT_PRIMITIVE_ID);
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         added_gs.reads_id |=
            instr->type == nir_instr_type_intrinsic &&
            nir_instr_as_intrinsic(instr)->intrinsic ==
               nir_intrinsic_load_primitive_id;
      }
   }
   return real_create_gs(pctx, state);
}

/*
 * Draws
 */
#define PATCH_VERTICES 3

struct draw {
   enum mesa_prim mode;
   unsigned prims, instances;
   unsigned first, base_instance;
   bool indirect;
};

static struct pipe_resource *
create_buffer(struct pipe_screen *screen, unsigned size)
{
   struct pipe_resource *buf = pipe_buffer_create(
      screen, PIPE_BIND_COMMAND_ARGS_BUFFER, PIPE_USAGE_DEFAULT, size);
   CHECK(buf);
   return buf;
}

static void
run_draw(struct pipe_context *pctx, struct pipe_resource *args,
         const struct draw *d, const struct fs_reads *reads, void *fs)
{
   leaf_count = 0;
   cpu_layout_ok = true;
   cur_reads = reads;
   util_dynarray_clear(&cpu_prims);

   pctx->bind_fs_state(pctx, fs);

   struct pipe_draw_info info = {
      .mode = d->mode,
      .start_instance = d->base_instance,
      .instance_count = d->instances,
   };
   struct pipe_draw_start_count_bias draw = {
      .start = d->first,
      .count = d->prims * (d->mode == MESA_PRIM_PATCHES
                              ? PATCH_VERTICES
                              : mesa_vertices_per_prim(d->mode)),
   };
   struct pipe_draw_indirect_info indirect = {
      .buffer = args,
      .draw_count = 1,
      .stride = 16,
   };
   if (d->indirect) {
      const uint32_t words[4] = {draw.count, d->instances, d->first,
                                 d->base_instance};
      pipe_buffer_write(pctx, args, 0, sizeof(words), words);
   }
   pctx->draw_vbo(pctx, &info, 0, d->indirect ? &indirect : NULL,
                  d->indirect ? NULL : &draw, 1);
   EXPECT(leaf_count > 0);
}

/* What one innermost draw exports, given what the fragment shader reads. */
static void
expect_exports(const struct leaf *leaf, const struct fs_reads *reads)
{
   EXPECT(leaf->drawn);
   EXPECT(!leaf->hw_id);
   EXPECT(leaf->writes_id == reads->id);
   EXPECT(leaf->id_components == reads->id);
   EXPECT((leaf->id_index != 0) == reads->id);
   if (reads->varyings) {
      EXPECT(leaf->var_index[0] && leaf->var_index[1]);
      EXPECT(leaf->var_index[0] != leaf->var_index[1]);
   }
   if (reads->id && reads->varyings) {
      EXPECT(leaf->id_index != leaf->var_index[0] &&
             leaf->id_index != leaf->var_index[1]);
   }
}

/* Smooth and flat words. Varyings that are not read count as smooth. */
static uint32_t
varying_counts(const struct fs_reads *reads, bool only_read)
{
   const unsigned id = reads->id;
   return reads->varyings ? 4 | (4 + id) << 8 : (only_read ? 0 : 8) | id << 8;
}

/* The primitives of all instances, one after the other. Varying 1 is the ID
 * too, or the vertex ID without tessellation. */
static void
expect_cpu_ids(const struct draw *d, unsigned base)
{
   const bool adjacency = d->mode == MESA_PRIM_TRIANGLES_ADJACENCY;
   const unsigned total = util_dynarray_num_elements(&cpu_prims, struct prim_ids);
   const unsigned patches = d->prims * d->instances;
   const unsigned per_patch = total / patches;

   EXPECT(cpu_layout_ok);
   EXPECT(per_patch > (adjacency ? 0 : 1) && per_patch * patches == total);

   unsigned wrong = 0, differ = 0;
   for (unsigned i = 0; per_patch && i < total; ++i) {
      const struct prim_ids *prim =
         util_dynarray_element(&cpu_prims, struct prim_ids, i);
      const unsigned id = (i / per_patch) % d->prims;
      wrong += prim->id != base + id;
      differ += cur_reads->varyings &&
                prim->varying != (adjacency ? id * 6 + 4 : base + id);
   }
   EXPECT(wrong == 0);
   EXPECT(differ == 0);
}

static void
set_low_levels(struct pipe_context *pctx)
{
   pctx->set_tess_state(pctx, (float[]){2, 2, 2, 2}, (float[]){2, 2});
}

static void
test_tess(struct pipe_context *pctx, struct pipe_resource *args, bool m5,
          const struct tess_mode *mode, void *tes, void **fs)
{
   static const struct {
      const char *name;
      struct draw draw;
   } draws[] = {
      {"one instance", {MESA_PRIM_PATCHES, 3, 1}},
      {"instances", {MESA_PRIM_PATCHES, 3, 2, .first = 6, .base_instance = 5}},
      {"indirect", {MESA_PRIM_PATCHES, 3, 2, .first = 6, .base_instance = 5,
                    .indirect = true}},
      /* M5 takes this in parts. */
      {"large", {MESA_PRIM_PATCHES, 1500, 2, .first = 3}},
   };

   /* The highest levels, for which M5 sets the most memory aside. */
   pctx->set_tess_state(pctx, (float[]){64, 64, 64, 64}, (float[]){64, 64});
   pctx->bind_tes_state(pctx, tes);
   for (unsigned i = 0; i < ARRAY_SIZE(draws); ++i) {
      for (unsigned f = 0; f < ARRAY_SIZE(fs_reads); ++f) {
         const struct draw *d = &draws[i].draw;
         const struct fs_reads *reads = &fs_reads[f];

         /* Forget what the patches before took from the heap. */
         agx_context(pctx)->tess_heap.patch_B = 0;

         snprintf(label, sizeof(label), "%s, %s, fragment shader reads %s",
                  mode->name, draws[i].name, reads->name);
         run_draw(pctx, args, d, reads, fs[f]);

         unsigned last_part = 0;
         for (unsigned l = 0; l < leaf_count; ++l) {
            EXPECT(!leaves[l].gs);
            EXPECT(leaves[l].in_tess);
            EXPECT(!leaves[l].swtnl);
            expect_exports(&leaves[l], reads);
            EXPECT(leaves[l].counts == varying_counts(reads, false));
            last_part = MAX2(last_part, leaves[l].first_patch);
         }
         EXPECT((last_part > 0) == (m5 && d->prims == 1500));
         pctx->flush(pctx, NULL, 0);
      }
   }
   pctx->bind_tes_state(pctx, NULL);
   set_low_levels(pctx);
}

/* An application's geometry shader writes the ID for the fragment shader. */
static void
test_app_gs(struct pipe_context *pctx, bool cpu, void *tes, void *gs, void **fs)
{
   static const struct draw draws[] = {
      {MESA_PRIM_PATCHES, 3, 2},
      /* The draw module tessellates this into more vertices than 16-bit indices
       * reach. */
      {MESA_PRIM_PATCHES, 12000, 1},
   };

   pctx->bind_tes_state(pctx, tes);
   pctx->bind_gs_state(pctx, gs);
   for (unsigned i = 0; i < ARRAY_SIZE(draws); ++i) {
      for (unsigned f = 1; f < 3; ++f) {
         const struct draw *d = &draws[i];

         snprintf(label, sizeof(label),
                  "application geometry shader, %u patches, fragment shader "
                  "reads %s", d->prims, fs_reads[f].name);
         run_draw(pctx, NULL, d, &fs_reads[f], fs[f]);
         for (unsigned l = 0; l < leaf_count; ++l) {
            EXPECT(leaves[l].gs == !cpu);
            expect_exports(&leaves[l], &fs_reads[f]);
         }
         if (cpu)
            expect_cpu_ids(d, GS_ID_BASE);
         pctx->flush(pctx, NULL, 0);
      }
   }
   pctx->bind_gs_state(pctx, NULL);
   pctx->bind_tes_state(pctx, NULL);
}

/* An active primitives generated query adds a geometry shader to patch draws
 * and to indirect ones. The hardware counts what that one outputs, all
 * instances together. */

static nir_shader *
build_wide_tes(unsigned nr_vec4, unsigned tail_comps, unsigned clip_dists)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL,
                                                  &agx_nir_options, "wide-tes");
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
   nir_def *coord = nir_load_tess_coord(&b);
   nir_def *pos = nir_vec4(&b, nir_channel(&b, coord, 0),
                           nir_channel(&b, coord, 1), nir_imm_float(&b, 0),
                           nir_imm_float(&b, 1));
   nir_variable *pvar = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_store_var(&b, pvar, pos, 0xf);

   for (unsigned i = 0; i < nr_vec4; ++i) {
      nir_variable *v = nir_create_variable_with_location(
         b.shader, nir_var_shader_out, VARYING_SLOT_VAR0 + i,
         glsl_vec4_type());
      nir_store_var(&b, v, nir_fadd_imm(&b, pos, (float)(i + 1)), 0xf);
   }
   if (tail_comps) {
      nir_variable *v = nir_create_variable_with_location(
         b.shader, nir_var_shader_out, VARYING_SLOT_VAR0 + nr_vec4,
         glsl_vector_type(GLSL_TYPE_FLOAT, tail_comps));
      nir_store_var(&b, v, nir_trim_vector(&b, pos, tail_comps),
                    BITFIELD_MASK(tail_comps));
   }
   if (clip_dists) {
      nir_variable *cd = nir_variable_create(
         b.shader, nir_var_shader_out,
         glsl_array_type(glsl_float_type(), clip_dists, 0), "clip_dist");
      cd->data.location = VARYING_SLOT_CLIP_DIST0;
      cd->data.compact = true;
      b.shader->info.clip_distance_array_size = clip_dists;
      for (unsigned i = 0; i < clip_dists; ++i) {
         nir_store_array_var_imm(&b, cd, i, nir_imm_float(&b, 1.0f), 0x1);
      }
   }
   return finish(&b);
}

static nir_shader *
build_wide_fs(unsigned nr_vec4, unsigned tail_comps, unsigned clip_dists)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "wide-fs");
   nir_variable *id = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_PRIMITIVE_ID, glsl_int_type());
   id->data.interpolation = INTERP_MODE_FLAT;
   nir_def *sum = nir_replicate(&b, nir_u2f32(&b, nir_load_var(&b, id)), 4);

   for (unsigned i = 0; i < nr_vec4; ++i) {
      nir_variable *v = nir_create_variable_with_location(
         b.shader, nir_var_shader_in, VARYING_SLOT_VAR0 + i, glsl_vec4_type());
      sum = nir_fadd(&b, sum, nir_load_var(&b, v));
   }
   if (tail_comps) {
      nir_variable *v = nir_create_variable_with_location(
         b.shader, nir_var_shader_in, VARYING_SLOT_VAR0 + nr_vec4,
         glsl_vector_type(GLSL_TYPE_FLOAT, tail_comps));
      nir_def *t = nir_load_var(&b, v);
      sum = nir_fadd(&b, sum, nir_replicate(&b, nir_channel(&b, t, 0), 4));
   }
   if (clip_dists) {
      nir_variable *cd = nir_variable_create(
         b.shader, nir_var_shader_in,
         glsl_array_type(glsl_float_type(), clip_dists, 0), "clip_dist");
      cd->data.location = VARYING_SLOT_CLIP_DIST0;
      cd->data.compact = true;
      b.shader->info.clip_distance_array_size = clip_dists;
      for (unsigned i = 0; i < clip_dists; ++i) {
         sum = nir_fadd(&b, sum,
                        nir_replicate(&b, nir_load_array_var_imm(&b, cd, i), 4));
      }
   }
   nir_variable *out = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, FRAG_RESULT_DATA0, glsl_vec4_type());
   nir_store_var(&b, out, sum, 0xf);
   return finish(&b);
}

/* The hardware interpolates at most 124 user varying words. Adding
 * gl_PrimitiveID for tessellation (either in the evaluation shader or in a
 * driver-added passthrough geometry shader) must not push the UVS layout past
 * 124 words (mesa#3953). */
static void
test_max_user_words(struct pipe_context *pctx, struct pipe_resource *args)
{
   static const struct {
      const char *name;
      unsigned nr_vec4, tail_comps, clip_dists;
      bool expect_id;
      unsigned expect_words;
   } cases[] = {
      {"30 vec4 (120 + ID = 121)", 30, 0, 0, true, 121},
      {"30 vec4 + vec3 (123 + ID = 124)", 30, 3, 0, true, 124},
      {"31 vec4 (124, drops ID)", 31, 0, 0, false, 124},
      {"30 vec4 + 4 clip distances (124, drops ID)", 30, 0, 4, false, 124},
   };
   const struct draw d = {MESA_PRIM_PATCHES, 3, 1};
   const struct fs_reads reads_id = {"ID", true, false};
   struct pipe_query *query =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(query);

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct pipe_shader_state state = {.type = PIPE_SHADER_IR_NIR};
      state.ir.nir = build_wide_tes(cases[i].nr_vec4, cases[i].tail_comps,
                                    cases[i].clip_dists);
      void *tes = pctx->create_tes_state(pctx, &state);
      state.ir.nir = build_wide_fs(cases[i].nr_vec4, cases[i].tail_comps,
                                   cases[i].clip_dists);
      void *fs = pctx->create_fs_state(pctx, &state);
      CHECK(tes && fs);
      pctx->bind_tes_state(pctx, tes);

      for (unsigned with_gs = 0; with_gs < 2; ++with_gs) {
         if (with_gs)
            CHECK(pctx->begin_query(pctx, query));
         snprintf(label, sizeof(label), "max user words, %s, %s",
                  with_gs ? "passthrough GS" : "direct TES", cases[i].name);
         run_draw(pctx, args, &d, &reads_id, fs);
         const bool g18_no_scratch =
            agx_chip_is_agx3d(agx_device(pctx->screen)->chip) && with_gs &&
            !(agx_device(pctx->screen)->params.features &
              DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH);
         for (unsigned l = 0; l < leaf_count; ++l) {
            if (!g18_no_scratch)
               EXPECT(leaves[l].drawn);
            EXPECT(leaves[l].gs == (bool)with_gs);
            EXPECT(leaves[l].user_words == cases[i].expect_words);
            EXPECT(leaves[l].user_words <= AGX_MAX_INTERPOLATED_WORDS);
            EXPECT(leaves[l].writes_id == cases[i].expect_id);
            EXPECT(leaves[l].hw_id == !cases[i].expect_id);
         }
         pctx->flush(pctx, NULL, 0);
         if (with_gs)
            CHECK(pctx->end_query(pctx, query));
      }

      pctx->bind_tes_state(pctx, NULL);
      pctx->bind_fs_state(pctx, NULL);
      pctx->delete_tes_state(pctx, tes);
      pctx->delete_fs_state(pctx, fs);
   }
   pctx->destroy_query(pctx, query);
}

static void
test_added_gs(struct pipe_context *pctx, struct pipe_resource *args, void **tes,
              void **fs)
{
   struct pipe_query *query =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(query && pctx->begin_query(pctx, query));

   for (unsigned m = 0; m <= ARRAY_SIZE(modes); ++m) {
      const bool tess = m < ARRAY_SIZE(modes);
      const struct draw d = {tess ? MESA_PRIM_PATCHES : MESA_PRIM_TRIANGLES, 3,
                             2, .indirect = !tess};
      pctx->bind_tes_state(pctx, tess ? tes[m] : NULL);
      for (unsigned f = 0; f < ARRAY_SIZE(fs_reads); ++f) {
         snprintf(label, sizeof(label),
                  "primitives generated query, %s, fragment shader reads %s",
                  tess ? modes[m].name : "no tessellation", fs_reads[f].name);
         added_gs.count = 0;
         run_draw(pctx, args, &d, &fs_reads[f], fs[f]);
         for (unsigned l = 0; l < leaf_count; ++l) {
            EXPECT(leaves[l].gs);
            expect_exports(&leaves[l], &fs_reads[f]);
         }

         /* One with the ID and one without, each made once. */
         EXPECT(added_gs.count == (f < 2));
         if (added_gs.count) {
            EXPECT(added_gs.reads_id == fs_reads[f].id);
            EXPECT(added_gs.writes_id == fs_reads[f].id);
         }
         pctx->flush(pctx, NULL, 0);
      }
   }
   pctx->bind_tes_state(pctx, NULL);
   pctx->end_query(pctx, query);
   pctx->destroy_query(pctx, query);
}

/* So do adjacency primitives. */
static void
test_adjacency(struct pipe_context *pctx, bool m5, void **fs)
{
   const struct draw d = {MESA_PRIM_TRIANGLES_ADJACENCY, 3, 2};
   for (unsigned f = 0; f < ARRAY_SIZE(fs_reads); ++f) {
      snprintf(label, sizeof(label), "adjacency, fragment shader reads %s",
               fs_reads[f].name);
      run_draw(pctx, NULL, &d, &fs_reads[f], fs[f]);
      for (unsigned l = 0; l < leaf_count; ++l) {
         EXPECT(leaves[l].gs == !m5);
         expect_exports(&leaves[l], &fs_reads[f]);
      }
      if (m5 && fs_reads[f].id)
         expect_cpu_ids(&d, 0);
      pctx->flush(pctx, NULL, 0);
   }
}

/* Without tessellation, the hardware's count is the right one. */
static void
test_plain(struct pipe_context *pctx, void **fs)
{
   const struct draw d = {MESA_PRIM_TRIANGLES, 3, 2};
   for (unsigned f = 0; f < 3; ++f) {
      snprintf(label, sizeof(label),
               "no tessellation, fragment shader reads %s", fs_reads[f].name);
      run_draw(pctx, NULL, &d, &fs_reads[f], fs[f]);
      EXPECT(leaf_count == 1);
      EXPECT(leaves[0].hw_id == fs_reads[f].id);
      EXPECT(!leaves[0].writes_id);
      pctx->flush(pctx, NULL, 0);
   }
}

/* M5 draws some framebuffers an attachment at a time. Only the pass of the
 * output that uses the ID has a fragment shader that reads it. */
static void
test_split_mrt(struct pipe_context *pctx, void *tes)
{
   const struct draw d = {MESA_PRIM_PATCHES, 3, 2};
   pctx->bind_tes_state(pctx, tes);
   for (unsigned output = 0; output < 2; ++output) {
      struct pipe_shader_state state = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = build_fs(&fs_reads[1], 2, output),
      };
      void *fs = pctx->create_fs_state(pctx, &state);
      CHECK(fs);
      snprintf(label, sizeof(label), "attachment %u of two uses the ID", output);
      run_draw(pctx, NULL, &d, &fs_reads[1], fs);
      EXPECT(leaf_count == 2);
      for (unsigned l = 0; l < leaf_count; ++l) {
         EXPECT(leaves[l].split_mrt);
         EXPECT(leaves[l].drawn);
         EXPECT(!leaves[l].hw_id);
         EXPECT(leaves[l].writes_id == (leaves[l].rt == output));
      }
      pctx->flush(pctx, NULL, 0);
      pctx->bind_fs_state(pctx, NULL);
      pctx->delete_fs_state(pctx, fs);
   }
   pctx->bind_tes_state(pctx, NULL);
}

/*
 * The value. Run the lowered evaluation shader for vertices of each patch.
 */
struct tes_run {
   struct poly_tess_params params;
   uint32_t raw_id;
   uint32_t patch_id, app_id;
   unsigned writes;
};

static bool
tes_run_intrinsic(struct hk_eval_env *env, nir_intrinsic_instr *intr)
{
   struct tes_run *run = env->data;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_id:
      env->ssa[intr->def.index][0] = run->raw_id;
      return true;
   case nir_intrinsic_load_tess_param_buffer_poly:
      env->ssa[intr->def.index][0] = (uintptr_t)&run->params;
      return true;
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant: {
      const uint64_t base = (uintptr_t)&run->params;
      const uint64_t addr = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      const unsigned size_B = intr->def.bit_size / 8;
      CHECK(addr >= base && addr + intr->def.num_components * size_B <=
                               base + sizeof(run->params));
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         uint64_t value = 0;
         memcpy(&value, (const uint8_t *)(uintptr_t)addr + c * size_B, size_B);
         env->ssa[intr->def.index][c] = value;
      }
      return true;
   }
   case nir_intrinsic_store_output: {
      const unsigned slot = nir_intrinsic_io_semantics(intr).location;
      if (slot == VARYING_SLOT_PRIMITIVE_ID) {
         run->patch_id = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
         run->writes++;
      } else if (slot == VARYING_SLOT_VAR0) {
         run->app_id = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      }
      return true;
   }
   default:
      return false;
   }
}

static nir_shader *
build_lowered_tes(const struct tess_mode *mode)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL,
                                                  &agx_nir_options, "tes");
   b.shader->info.tess._primitive_mode = mode->mode;
   b.shader->info.tess.point_mode = mode->points;
   b.shader->info.io_lowered = true;
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1);
   nir_store_output(&b, nir_load_primitive_id(&b), nir_imm_int(&b, 0),
                    .write_mask = 0x1, .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_VAR0,
                    .io_semantics.num_slots = 1);

   /* The driver marks it like this when it creates the shader. */
   nir_shader *nir = finish(&b);
   nir->info.stage = MESA_SHADER_VERTEX;
   nir->info.vs.tes_poly = true;
   return nir;
}

static unsigned
count_id_stores(nir_shader *nir)
{
   unsigned count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         count += intr->intrinsic == nir_intrinsic_store_output &&
                  nir_intrinsic_io_semantics(intr).location ==
                     VARYING_SLOT_PRIMITIVE_ID;
      }
   }
   return count;
}

static void
test_value(const struct tess_mode *mode, bool split)
{
   snprintf(label, sizeof(label), "value, %s%s", mode->name,
            split ? ", in parts" : "");

   nir_shader *nir = build_lowered_tes(mode);
   agx_nir_lower_tes(nir, true, split, false);
   EXPECT(count_id_stores(nir) == 0);
   ralloc_free(nir);

   nir = build_lowered_tes(mode);
   agx_nir_lower_tes(nir, false, split, false);
   EXPECT(count_id_stores(nir) == 1);
   ralloc_free(nir);

   nir = build_lowered_tes(mode);
   agx_nir_lower_tes(nir, true, split, true);
   EXPECT(count_id_stores(nir) == 1);
   nir_validate_shader(nir, "patch index");

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_index_ssa_defs(impl);
   struct tes_run run = {.params.first_patch = split ? 655 : 0};
   struct hk_eval_env env = {
      .ssa = calloc(impl->ssa_alloc + 1, sizeof(*env.ssa)),
      .num_ssa = impl->ssa_alloc + 1,
      .intrinsic = tes_run_intrinsic,
      .data = &run,
   };
   CHECK(env.ssa);

   /* One draw has the patches of all instances, one after the other. */
   static const unsigned patches[] = {1, 2, 5, 64};
   static const unsigned vertices[] = {0, 1, 9, POLY_TES_PATCH_ID_STRIDE - 1};
   unsigned wrong = 0, wrong_app = 0;
   for (unsigned p = 0; p < ARRAY_SIZE(patches); ++p) {
      run.params.patches_per_instance = patches[p];
      for (unsigned i = 0; i < patches[p] * 3; ++i) {
         for (unsigned v = 0; v < ARRAY_SIZE(vertices); ++v) {
            const uint32_t id = run.params.first_patch + i % patches[p];
            run.raw_id = i * POLY_TES_PATCH_ID_STRIDE + vertices[v];
            run.patch_id = run.app_id = ~0u;
            run.writes = 0;
            nir_block *prev = NULL;
            hk_eval_cf_list(&env, &impl->body, &prev);
            wrong += run.writes != 1 || run.patch_id != id;
            wrong_app += run.app_id != id;
         }
      }
   }
   EXPECT(wrong == 0);
   EXPECT(wrong_app == 0);
   free(env.ssa);
   ralloc_free(nir);
}

static struct pipe_resource *
create_target(struct pipe_screen *screen, unsigned samples)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &templ);
   CHECK(rt);
   return rt;
}

static void
bind_targets(struct pipe_context *pctx, struct pipe_resource **rt, unsigned count)
{
   struct pipe_framebuffer_state fb = {
      .width = 64, .height = 64, .layers = 1, .nr_cbufs = count,
   };
   for (unsigned i = 0; i < count; ++i)
      fb.cbufs[i] = (struct pipe_surface){.texture = rt[i],
                                          .format = rt[i]->format};
   pctx->set_framebuffer_state(pctx, &fb);
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   const char *chip = getenv("ASAHI_SHIM_CHIP");
   CHECK(chip);
   glsl_type_singleton_init_or_ref();

   for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m) {
      test_value(&modes[m], false);
      test_value(&modes[m], true);
   }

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
   CHECK(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   real_draw_vbo = pctx->draw_vbo;
   pctx->draw_vbo = hook_draw_vbo;
   real_create_gs = pctx->create_gs_state;
   util_dynarray_init(&cpu_prims, NULL);

   const bool m5 = agx_chip_g17_m5(agx_device(screen)->chip);

   struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .multisample = true,
      .point_size = 1,
      .line_width = 1,
   };
   struct pipe_blend_state blend = {
      .independent_blend_enable = true,
      .max_rt = 1,
      .rt[0].colormask = 0xf,
      .rt[1].colormask = 0xf,
   };
   struct pipe_depth_stencil_alpha_state depth = {0};
   void *cso_rast = pctx->create_rasterizer_state(pctx, &rast);
   void *cso_blend = pctx->create_blend_state(pctx, &blend);
   void *cso_depth = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   void *cso_ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   CHECK(cso_rast && cso_blend && cso_depth && cso_ve);
   pctx->bind_rasterizer_state(pctx, cso_rast);
   pctx->bind_blend_state(pctx, cso_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->bind_vertex_elements_state(pctx, cso_ve);

   struct pipe_resource *rt = create_target(screen, 0);
   struct pipe_resource *ms[2] = {create_target(screen, 4),
                                  create_target(screen, 4)};
   struct pipe_resource *args = create_buffer(screen, 16);
   const struct pipe_viewport_state vp = {
      .scale = {32, 32, 0.5},
      .translate = {32, 32, 0.5},
   };
   bind_targets(pctx, &rt, 1);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->set_patch_vertices(pctx, PATCH_VERTICES);
   set_low_levels(pctx);

   struct pipe_shader_state state = {.type = PIPE_SHADER_IR_NIR};
   void *tes[ARRAY_SIZE(modes)], *fs[ARRAY_SIZE(fs_reads)];
   state.ir.nir = build_vs();
   void *vs = pctx->create_vs_state(pctx, &state);
   state.ir.nir = build_gs();
   void *gs = pctx->create_gs_state(pctx, &state);
   CHECK(vs && gs);
   for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m) {
      state.ir.nir = build_tes(&modes[m]);
      tes[m] = pctx->create_tes_state(pctx, &state);
      CHECK(tes[m]);
   }
   for (unsigned f = 0; f < ARRAY_SIZE(fs_reads); ++f) {
      state.ir.nir = build_fs(&fs_reads[f], 1, 0);
      fs[f] = pctx->create_fs_state(pctx, &state);
      CHECK(fs[f]);
   }
   pctx->create_gs_state = hook_create_gs;
   pctx->bind_vs_state(pctx, vs);

   for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m)
      test_tess(pctx, args, m5, &modes[m], tes[m], fs);
   test_adjacency(pctx, m5, fs);
   if (m5) {
      bind_targets(pctx, ms, 2);
      test_split_mrt(pctx, tes[0]);
      bind_targets(pctx, &rt, 1);
   } else {
      test_added_gs(pctx, args, tes, fs);
      test_max_user_words(pctx, args);
      test_plain(pctx, fs);
   }

   /* M5 runs both stages in the draw module, if that has LLVM. */
   pctx->bind_gs_state(pctx, gs);
   const bool gs_on_gpu = agx_m5_gpu_tess(ctx);
   pctx->bind_gs_state(pctx, NULL);
   if (!gs_on_gpu)
      test_app_gs(pctx, m5, tes[0], gs, fs);

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_gs_state(pctx, gs);
   for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m)
      pctx->delete_tes_state(pctx, tes[m]);
   for (unsigned f = 0; f < ARRAY_SIZE(fs_reads); ++f)
      pctx->delete_fs_state(pctx, fs[f]);
   pctx->delete_rasterizer_state(pctx, cso_rast);
   pctx->delete_blend_state(pctx, cso_blend);
   pctx->delete_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->delete_vertex_elements_state(pctx, cso_ve);
   pctx->destroy(pctx);
   pipe_resource_reference(&args, NULL);
   pipe_resource_reference(&rt, NULL);
   pipe_resource_reference(&ms[0], NULL);
   pipe_resource_reference(&ms[1], NULL);
   screen->destroy(screen);
   util_dynarray_fini(&cpu_prims);
   glsl_type_singleton_decref();

   printf("%s%s: %u failures\n", chip,
          m5 && gs_on_gpu ? " without LLVM" : "", failures);
   return failures ? 1 : 0;
}
