/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "nir_test.h"
#include "nir_xfb_info.h"

namespace {

class nir_gather_xfb_info_test : public nir_test {
protected:
   nir_gather_xfb_info_test()
      : nir_test("nir_gather_xfb_info_test", MESA_SHADER_VERTEX)
   {
   }

   /* An output that has a transform feedback buffer. */
   nir_variable *output(const glsl_type *type, gl_varying_slot location)
   {
      nir_variable *var =
         nir_variable_create(b->shader, nir_var_shader_out, type, "out");
      var->data.location = location;
      var->data.explicit_xfb_buffer = true;
      var->data.explicit_xfb_stride = true;
      var->data.xfb.stride = 16;
      return var;
   }

   void gather()
   {
      nir_gather_xfb_info_with_varyings(b->shader, b->shader, &varyings);
      nir_validate_shader(b->shader, "after gathering the xfb info");
   }

   nir_xfb_varyings_info *varyings = NULL;
};

TEST_F(nir_gather_xfb_info_test, output_with_offset)
{
   nir_variable *var = output(glsl_vec4_type(), VARYING_SLOT_VAR0);
   var->data.explicit_offset = true;
   output(glsl_vec4_type(), VARYING_SLOT_VAR1);

   gather();

   ASSERT_NE(b->shader->xfb_info, nullptr);
   EXPECT_EQ(b->shader->xfb_info->buffers_written, 1);
   EXPECT_EQ(b->shader->xfb_info->buffers[0].stride, 16);
   ASSERT_EQ(b->shader->xfb_info->output_count, 1);
   EXPECT_EQ(b->shader->xfb_info->outputs[0].location, VARYING_SLOT_VAR0);
   ASSERT_NE(varyings, nullptr);
   EXPECT_EQ(varyings->varying_count, 1);
}

/* layout(xfb_buffer = 0, xfb_stride = 16) out, and no xfb_offset */
TEST_F(nir_gather_xfb_info_test, output_without_offset)
{
   output(glsl_vec4_type(), VARYING_SLOT_VAR0);

   gather();

   EXPECT_EQ(b->shader->xfb_info, nullptr);
   EXPECT_EQ(varyings, nullptr);
}

TEST_F(nir_gather_xfb_info_test, block_array_without_offset)
{
   const glsl_struct_field field(glsl_vec4_type(), "v");
   const glsl_type *block = glsl_interface_type(
      &field, 1, GLSL_INTERFACE_PACKING_STD140, false, "block");
   nir_variable *var = output(glsl_array_type(block, 2, 0), VARYING_SLOT_VAR0);
   var->interface_type = block;

   gather();

   EXPECT_EQ(b->shader->xfb_info, nullptr);
   EXPECT_EQ(varyings, nullptr);
}

/* What was gathered before does not stay. */
TEST_F(nir_gather_xfb_info_test, offset_removed)
{
   nir_variable *var = output(glsl_vec4_type(), VARYING_SLOT_VAR0);
   var->data.explicit_offset = true;
   nir_shader_gather_xfb_info(b->shader);
   ASSERT_NE(b->shader->xfb_info, nullptr);

   var->data.explicit_offset = false;
   nir_shader_gather_xfb_info(b->shader);
   EXPECT_EQ(b->shader->xfb_info, nullptr);
}

} // namespace
