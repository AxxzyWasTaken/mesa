/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <stdlib.h>

#include "gl_nir_linker.h"
#include "main/consts_exts.h"
#include "main/shader_types.h"
#include "nir.h"
#include "util/ralloc.h"

/* Linking a SPIR-V program frees the names of the varyings that the link before
 * it captured. No later link may free them again, and neither may the end of
 * the program.
 */
class link_xfb : public ::testing::Test {
public:
   virtual void SetUp()
   {
      glsl_type_singleton_init_or_ref();
      mem_ctx = ralloc_context(NULL);
      consts = rzalloc(mem_ctx, struct gl_constants);
      prog = rzalloc(mem_ctx, struct gl_shader_program);
   }

   virtual void TearDown()
   {
      /* As _mesa_clear_shader_program_data() and _mesa_free_shader_program_data()
       * do. The names of a SPIR-V program are NULL. */
      free(prog->TransformFeedback.VaryingNames);
      ralloc_free(mem_ctx);
      glsl_type_singleton_decref();
   }

   /* Link a vertex shader with an output that may be in a transform feedback
    * buffer, and may have an offset there. */
   void link(bool buffer, bool offset)
   {
      nir_shader *nir = nir_shader_create(mem_ctx, MESA_SHADER_VERTEX, &options);
      nir_variable *var = nir_variable_create(nir, nir_var_shader_out,
                                              glsl_vec4_type(), "out");
      var->data.location = VARYING_SLOT_VAR0;
      var->data.explicit_xfb_buffer = buffer;
      var->data.explicit_offset = offset;
      var->data.xfb.stride = 16;

      struct gl_linked_shader *sh = rzalloc(mem_ctx, struct gl_linked_shader);
      sh->Stage = MESA_SHADER_VERTEX;
      sh->Program = rzalloc(mem_ctx, struct gl_program);
      sh->Program->nir = nir;
      prog->_LinkedShaders[MESA_SHADER_VERTEX] = sh;
      prog->last_vert_prog = sh->Program;
      gl_nir_link_assign_xfb_resources(consts, prog);
   }

   void expect_varyings(unsigned count)
   {
      EXPECT_EQ(prog->TransformFeedback.NumVarying, count);
      EXPECT_EQ(prog->TransformFeedback.VaryingNames != NULL, count != 0);
      struct gl_transform_feedback_info *linked =
         prog->last_vert_prog->sh.LinkedTransformFeedback;
      ASSERT_NE(linked, nullptr);
      EXPECT_EQ(linked->NumVarying, count);
      EXPECT_EQ(linked->NumOutputs, count);
      EXPECT_EQ(linked->ActiveBuffers, count ? 1u : 0u);
   }

   const nir_shader_compiler_options options = {};
   void *mem_ctx;
   struct gl_constants *consts;
   struct gl_shader_program *prog;
};

TEST_F(link_xfb, relink_without_buffer)
{
   link(true, true);
   expect_varyings(1);
   link(false, false);
   expect_varyings(0);
   link(false, false);
   expect_varyings(0);
}

TEST_F(link_xfb, relink_without_offset)
{
   link(true, true);
   expect_varyings(1);
   link(true, false);
   expect_varyings(0);
   link(true, true);
   expect_varyings(1);
}
