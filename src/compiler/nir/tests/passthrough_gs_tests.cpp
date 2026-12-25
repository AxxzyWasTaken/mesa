/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "nir_test.h"
#include "nir_xfb_info.h"

namespace {

/* A vertex shader that writes a position, clip distances and cull distances */
class nir_passthrough_gs_test : public nir_test {
protected:
   nir_passthrough_gs_test()
      : nir_test("nir_passthrough_gs_test", MESA_SHADER_VERTEX)
   {
      options.compact_arrays = true;
      nir_store_var(b, output(glsl_vec4_type(), VARYING_SLOT_POS),
                    nir_imm_vec4(b, 0, 0, 0, 1), 0xf);
   }

   nir_variable *output(const glsl_type *type, unsigned location)
   {
      nir_variable *var =
         nir_variable_create(b->shader, nir_var_shader_out, type, NULL);
      var->data.location = location;
      return var;
   }

   /* Both arrays share the slots, as nir_merge_clip_cull_distance_vars() leaves
    * them. */
   void distances(unsigned clip, unsigned cull)
   {
      const unsigned first[2] = {0, clip}, count[2] = {clip, cull};
      for (unsigned i = 0; i < 2; ++i) {
         if (!count[i])
            continue;

         nir_variable *var =
            output(glsl_array_type(glsl_float_type(), count[i], sizeof(float)),
                   VARYING_SLOT_CLIP_DIST0 + first[i] / 4);
         var->data.location_frac = first[i] % 4;
         var->data.compact = true;
         var->data.how_declared = nir_var_hidden;
         for (unsigned c = 0; c < count[i]; ++c)
            nir_store_array_var_imm(b, var, c, nir_imm_float(b, c), 0x1);
      }

      b->shader->info.clip_distance_array_size = clip;
      b->shader->info.cull_distance_array_size = cull;
   }

   void check(enum mesa_prim prim, enum mesa_prim out, unsigned clip,
              unsigned cull)
   {
      nir_shader_gather_info(b->shader, b->impl);

      nir_shader *gs = nir_create_passthrough_gs(&options, b->shader, prim, out,
                                                 false, false, false);
      EXPECT_EQ(gs->info.clip_distance_array_size, clip);
      EXPECT_EQ(gs->info.cull_distance_array_size, cull);
      EXPECT_EQ(gs->info.outputs_written, b->shader->info.outputs_written);
      ralloc_free(gs);
   }
};

/* The sizes say how many of the values clip, and which of them cull. */
TEST_F(nir_passthrough_gs_test, clip_distances)
{
   distances(2, 0);
   check(MESA_PRIM_POINTS, MESA_PRIM_POINTS, 2, 0);
   check(MESA_PRIM_LINES, MESA_PRIM_LINE_STRIP, 2, 0);
   check(MESA_PRIM_TRIANGLES, MESA_PRIM_TRIANGLE_STRIP, 2, 0);
   check(MESA_PRIM_TRIANGLES_ADJACENCY, MESA_PRIM_TRIANGLE_STRIP, 2, 0);
}

TEST_F(nir_passthrough_gs_test, cull_distances)
{
   distances(0, 3);
   check(MESA_PRIM_TRIANGLES, MESA_PRIM_TRIANGLE_STRIP, 0, 3);
}

TEST_F(nir_passthrough_gs_test, both_in_two_slots)
{
   distances(3, 5);
   check(MESA_PRIM_TRIANGLES, MESA_PRIM_TRIANGLE_STRIP, 3, 5);
}

TEST_F(nir_passthrough_gs_test, with_transform_feedback)
{
   distances(2, 1);

   nir_xfb_info *xfb =
      (nir_xfb_info *)rzalloc_size(b->shader, nir_xfb_info_size(1));
   xfb->buffers_written = 0x1;
   xfb->streams_written = 0x1;
   xfb->buffers[0].stride = 4;
   xfb->buffers[0].varying_count = 1;
   xfb->output_count = 1;
   xfb->outputs[0].location = VARYING_SLOT_CLIP_DIST0;
   xfb->outputs[0].component_offset = 1;
   xfb->outputs[0].component_mask = 0x2;
   b->shader->xfb_info = xfb;
   b->shader->info.has_transform_feedback_varyings = true;

   check(MESA_PRIM_TRIANGLES, MESA_PRIM_TRIANGLE_STRIP, 2, 1);
}

} /* namespace */
