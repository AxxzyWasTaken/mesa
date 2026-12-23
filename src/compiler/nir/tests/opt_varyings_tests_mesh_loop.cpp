/*
 * Copyright 2026 Aurora Silicon
 *
 * SPDX-License-Identifier: MIT
 */

#include "nir_opt_varyings_test.h"

/* A mesh shader can write all of its vertices with one store in a loop. The
 * value is then the same in all invocations of the workgroup, but it can be
 * another one for each vertex, so the fragment shader input has to be
 * interpolated as the fragment shader says.
 */

namespace {

class nir_opt_varyings_test_mesh_loop : public nir_opt_varyings_test {
 public:
   enum stored_value {
      VERTEX_VALUE, /* data[i] */
      EQUAL_VALUE,  /* data[0], loaded before the loop */
      CONSTANT,     /* 3.5 */
   };

   /* for (i = 0; i < 40; i++) out[i] = value; */
   void setup(stored_value stored, bool always_interpolate, unsigned interp,
              unsigned bit_size = 32)
   {
      if (always_interpolate) {
         options.io_options = (nir_io_options)
            (options.io_options | nir_io_always_interpolate_convergent_fs_inputs);
      }

      create_shaders(MESA_SHADER_MESH, MESA_SHADER_FRAGMENT);

      const nir_alu_type type = (nir_alu_type)(nir_type_float | bit_size);
      nir_def *first =
         nir_load_push_constant(b1, 1, bit_size, nir_imm_int(b1, 0));
      nir_intrinsic_set_range(nir_def_as_intrinsic(first), 160);
      nir_variable *counter =
         nir_local_variable_create(b1->impl, glsl_uint_type(), "i");
      nir_store_var(b1, counter, nir_imm_int(b1, 0), 0x1);
      nir_push_loop(b1);
      {
         nir_def *i = nir_load_var(b1, counter);
         nir_break_if(b1, nir_uge_imm(b1, i, 40));

         nir_def *value = first;
         if (stored == VERTEX_VALUE) {
            value = nir_load_push_constant(b1, 1, bit_size,
                                           nir_imul_imm(b1, i, 4));
            nir_intrinsic_set_range(nir_def_as_intrinsic(value), 160);
         } else if (stored == CONSTANT) {
            value = nir_imm_floatN_t(b1, 3.5, bit_size);
         }

         nir_io_semantics sem = {0};
         sem.location = VARYING_SLOT_VAR0;
         sem.num_slots = 1;
         nir_intrinsic_instr *store =
            nir_store_per_vertex_output(b1, value, i, nir_imm_int(b1, 0));
         nir_intrinsic_set_src_type(store, type);
         nir_intrinsic_set_io_semantics(store, sem);
         nir_store_var(b1, counter, nir_iadd_imm(b1, i, 1), 0x1);
      }
      nir_pop_loop(b1, NULL);
      NIR_PASS(_, b1->shader, nir_lower_vars_to_ssa);

      store_output(b2, (gl_varying_slot)FRAG_RESULT_DATA0, 0, type,
                   load_input(b2, VARYING_SLOT_VAR0, 0, type, 0, interp), 0,
                   false);
   }

   /* The mode with which the fragment shader reads its input. */
   glsl_interp_mode input_mode()
   {
      nir_foreach_block(block, b2->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_input)
               return INTERP_MODE_FLAT;
            if (intr->intrinsic == nir_intrinsic_load_interpolated_input)
               return (glsl_interp_mode)nir_intrinsic_interp_mode(
                  nir_def_as_intrinsic(intr->src[0].ssa));
         }
      }

      ADD_FAILURE() << "the fragment shader reads no input";
      return INTERP_MODE_NONE;
   }
};

TEST_F(nir_opt_varyings_test_mesh_loop, vertex_values_keep_perspective)
{
   setup(VERTEX_VALUE, false, INTERP_PERSP_PIXEL);
   opt_varyings();
   ASSERT_EQ(input_mode(), INTERP_MODE_SMOOTH);
}

TEST_F(nir_opt_varyings_test_mesh_loop, vertex_values_keep_perspective_always_interpolate)
{
   setup(VERTEX_VALUE, true, INTERP_PERSP_PIXEL);
   opt_varyings();
   ASSERT_EQ(input_mode(), INTERP_MODE_SMOOTH);
}

TEST_F(nir_opt_varyings_test_mesh_loop, vertex_values_keep_noperspective)
{
   setup(VERTEX_VALUE, false, INTERP_LINEAR_PIXEL);
   opt_varyings();
   ASSERT_EQ(input_mode(), INTERP_MODE_NOPERSPECTIVE);
}

TEST_F(nir_opt_varyings_test_mesh_loop, vertex_values_keep_perspective_16bit)
{
   setup(VERTEX_VALUE, false, INTERP_PERSP_PIXEL, 16);
   opt_varyings();
   ASSERT_EQ(input_mode(), INTERP_MODE_SMOOTH);
}

/* If all vertices get the same value, any mode gives it. */
TEST_F(nir_opt_varyings_test_mesh_loop, equal_values_become_flat)
{
   setup(EQUAL_VALUE, false, INTERP_PERSP_PIXEL);
   opt_varyings();
   ASSERT_EQ(input_mode(), INTERP_MODE_FLAT);
}

/* A constant is the same in every iteration. */
TEST_F(nir_opt_varyings_test_mesh_loop, constant_is_propagated)
{
   setup(CONSTANT, false, INTERP_PERSP_PIXEL);
   opt_varyings();
   ASSERT_EQ(b2->shader->info.inputs_read, 0u);
   ASSERT_TRUE(shader_contains_const_float(b2, 3.5, 32));
}

}
