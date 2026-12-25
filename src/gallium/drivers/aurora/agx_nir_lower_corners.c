/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx_state.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"

/*
 * glPolygonMode(GL_POINT) with a point size for each vertex.
 *
 * The hardware draws the corners of triangles as big as the draw's state says,
 * so all corners of a draw have one size. Real points have the size that the
 * vertex shader exports. This pass turns a geometry shader that outputs
 * triangle strips into one that outputs the corners of these triangles as
 * points.
 *
 * The rasterizer does not see the triangles any more. So what depends on them
 * is done here: culling, flat varyings, which have the value of the provoking
 * vertex, and edge flags, which hide corners.
 */

struct corner_output {
   /* Where the shader writes, a temporary now */
   nir_variable *next;

   /* The two vertices of the strip before that one */
   nir_variable *before[2];

   nir_variable *out;
   bool flat;
};

struct lower_corners_state {
   const struct agx_corner_key *key;

   struct corner_output *outputs;
   unsigned nr_outputs;

   /* Number of vertices in the strip so far */
   nir_variable *count;

   /* The edge flags of the vertices that come in, or NULL */
   nir_variable *edge_flags;
};

static nir_variable *
corner_variable(const struct corner_output *output, unsigned corner)
{
   assert(corner < 3);
   return corner < 2 ? output->before[corner] : output->next;
}

static void
copy_deref(nir_builder *b, nir_deref_instr *dst, nir_deref_instr *src)
{
   if (glsl_type_is_struct_or_ifc(dst->type)) {
      for (unsigned i = 0; i < glsl_get_length(dst->type); ++i) {
         copy_deref(b, nir_build_deref_struct(b, dst, i),
                    nir_build_deref_struct(b, src, i));
      }
   } else if (glsl_type_is_array_or_matrix(dst->type)) {
      for (unsigned i = 0; i < glsl_get_length(dst->type); ++i) {
         copy_deref(b, nir_build_deref_array_imm(b, dst, i),
                    nir_build_deref_array_imm(b, src, i));
      }
   } else {
      nir_store_deref(b, dst, nir_load_deref(b, src), ~0);
   }
}

static void
copy_variable(nir_builder *b, nir_variable *dst, nir_variable *src)
{
   copy_deref(b, nir_build_deref_var(b, dst), nir_build_deref_var(b, src));
}

/* Whether the triangle of the last three vertices is not culled. A triangle
 * without area counts as a back face. */
static nir_def *
is_visible(nir_builder *b, const struct lower_corners_state *state,
           nir_def *count)
{
   const struct corner_output *position = NULL;
   for (unsigned i = 0; i < state->nr_outputs; ++i) {
      if (state->outputs[i].out->data.location == VARYING_SLOT_POS)
         position = &state->outputs[i];
   }

   /* Without a position it is undefined where the triangle is. */
   if (!position)
      return nir_imm_true(b);

   /* Before the division by w, the sign of this determinant tells which way
    * round the triangle is. That is right even if some of the vertices are
    * behind the viewer, where the division would mirror them. */
   nir_def *xyw[3];
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *pos = nir_load_var(b, corner_variable(position, i));
      xyw[i] = nir_vec3(b, nir_channel(b, pos, 0), nir_channel(b, pos, 1),
                        nir_channel(b, pos, 3));
   }
   nir_def *area = nir_fdot(b, xyw[0], nir_cross3(b, xyw[1], xyw[2]));

   /* Every other triangle of a strip runs the other way round. */
   nir_def *odd = nir_ine_imm(b, nir_iand_imm(b, count, 1), 0);
   if (!state->key->front_ccw)
      odd = nir_inot(b, odd);
   area = nir_bcsel(b, odd, nir_fneg(b, area), area);

   nir_def *front = nir_flt(b, nir_imm_float(b, 0.0), area);
   return state->key->cull_face == PIPE_FACE_FRONT ? nir_inot(b, front) : front;
}

/* Output the corners of the triangle that the last three vertices are. */
static void
emit_corners(nir_builder *b, const struct lower_corners_state *state,
             nir_def *count)
{
   nir_if *visible = NULL;
   if (state->key->cull_face != PIPE_FACE_NONE)
      visible = nir_push_if(b, is_visible(b, state, count));

   const unsigned provoking = state->key->flatshade_first ? 0 : 2;
   for (unsigned corner = 0; corner < 3; ++corner) {
      nir_if *edge = NULL;
      if (state->edge_flags) {
         nir_def *flag = nir_load_array_var_imm(b, state->edge_flags, corner);
         edge = nir_push_if(b, nir_feq_imm(b, nir_channel(b, flag, 0), 1.0));
      }

      for (unsigned i = 0; i < state->nr_outputs; ++i) {
         const struct corner_output *output = &state->outputs[i];
         copy_variable(
            b, output->out,
            corner_variable(output, output->flat ? provoking : corner));
      }
      nir_emit_vertex(b, .stream_id = 0);

      if (edge)
         nir_pop_if(b, edge);
   }
   nir_end_primitive(b, .stream_id = 0);

   if (visible)
      nir_pop_if(b, visible);
}

static bool
lower_corners_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct lower_corners_state *state = data;

   if (intr->intrinsic == nir_intrinsic_end_primitive) {
      b->cursor = nir_instr_remove(&intr->instr);
      nir_store_var(b, state->count, nir_imm_int(b, 0), 0x1);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_emit_vertex)
      return false;

   /* What is inserted here comes before the instruction, so this pass does not
    * see the new vertices. */
   assert(nir_intrinsic_stream_id(intr) == 0 && "only points have streams");
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *count = nir_load_var(b, state->count);

   nir_if *triangle = nir_push_if(b, nir_uge_imm(b, count, 2));
   emit_corners(b, state, count);
   nir_pop_if(b, triangle);

   for (unsigned i = 0; i < state->nr_outputs; ++i) {
      const struct corner_output *output = &state->outputs[i];
      copy_variable(b, output->before[0], output->before[1]);
      copy_variable(b, output->before[1], output->next);
   }
   nir_store_var(b, state->count, nir_iadd_imm(b, count, 1), 0x1);
   nir_instr_remove(&intr->instr);
   return true;
}

bool
agx_nir_lower_corners(nir_shader *gs, const struct agx_corner_key *key)
{
   assert(gs->info.stage == MESA_SHADER_GEOMETRY);
   assert(gs->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP);

   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   struct corner_output outputs[VARYING_SLOT_MAX * 4];
   struct lower_corners_state state = {
      .key = key,
      .outputs = outputs,
      .count = nir_local_variable_create(impl, glsl_uint_type(), "vertices"),
   };

   nir_foreach_shader_out_variable_safe(var, gs) {
      assert(state.nr_outputs < ARRAY_SIZE(outputs));
      struct corner_output *output = &outputs[state.nr_outputs++];
      const unsigned slot = var->data.location;

      output->out = nir_variable_clone(var, gs);
      output->flat = slot == VARYING_SLOT_LAYER ||
                     slot == VARYING_SLOT_VIEWPORT ||
                     (slot < 64 && (key->flat & BITFIELD64_BIT(slot)));

      output->next = var;
      var->data.mode = nir_var_shader_temp;
      for (unsigned i = 0; i < ARRAY_SIZE(output->before); ++i)
         output->before[i] = nir_local_variable_create(impl, var->type, NULL);
   }
   nir_fixup_deref_modes(gs);

   for (unsigned i = 0; i < state.nr_outputs; ++i)
      nir_shader_add_variable(gs, outputs[i].out);

   if (key->edge_flags) {
      state.edge_flags = nir_find_variable_with_location(gs, nir_var_shader_in,
                                                         VARYING_SLOT_EDGE);
      assert(state.edge_flags);
   }

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_store_var(&b, state.count, nir_imm_int(&b, 0), 0x1);
   nir_shader_intrinsics_pass(gs, lower_corners_instr, nir_metadata_none,
                              &state);
   nir_progress(true, impl, nir_metadata_none);

   gs->info.gs.output_primitive = MESA_PRIM_POINTS;
   gs->info.gs.vertices_out = agx_corner_points(gs->info.gs.vertices_out);

   /* It would capture points. The driver does not use it with a target. */
   ralloc_free(gs->xfb_info);
   gs->xfb_info = NULL;
   gs->info.has_transform_feedback_varyings = false;
   memset(gs->info.xfb_stride, 0, sizeof(gs->info.xfb_stride));

   /* A shader that outputs a fixed number of vertices still does so. The driver
    * looks for that, so get rid of the counter. */
   NIR_PASS(_, gs, nir_lower_global_vars_to_local);
   NIR_PASS(_, gs, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp, UINT32_MAX);
   NIR_PASS(_, gs, nir_lower_vars_to_ssa);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, gs, nir_opt_copy_prop);
      NIR_PASS(progress, gs, nir_opt_remove_phis);
      NIR_PASS(progress, gs, nir_opt_constant_folding);
      NIR_PASS(progress, gs, nir_opt_dead_cf);
      NIR_PASS(progress, gs, nir_opt_dce);
   } while (progress);

   NIR_PASS(_, gs, nir_remove_dead_variables,
            nir_var_shader_temp | nir_var_function_temp, NULL);
   nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
   return true;
}
