/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"
#include "nir_builder.h"
#include "nir_test.h"

#include <vector>

class nir_lower_explicit_io_test : public nir_test {
protected:
   nir_lower_explicit_io_test()
      : nir_test::nir_test("nir_lower_explicit_io_test")
   {
      options.has_load_global_bounded = true;
   }

   /* Loads a vec4 from a bounds-checked storage buffer and returns the
    * component counts of the load_global_bounded it lowers to. */
   std::vector<unsigned> lower_ssbo_vec4_load(enum gl_access_qualifier access)
   {
      nir_def *idx = nir_load_local_invocation_index(b);
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *addr = nir_vec4(b, idx, zero, nir_imm_int(b, 64), zero);
      nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
         b, addr, nir_var_mem_ssbo, glsl_vec4_type(), 16, 16, 0);
      nir_load_deref_with_access(b, deref, access);

      nir_lower_explicit_io(b->shader, nir_var_mem_ssbo,
                            nir_address_format_64bit_bounded_global);

      std::vector<unsigned> comps;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_global_bounded)
               comps.push_back(nir_instr_as_intrinsic(instr)->num_components);
         }
      }
      return comps;
   }
};

TEST_F(nir_lower_explicit_io_test, ssbo_load_split_per_component)
{
   EXPECT_EQ(lower_ssbo_vec4_load((enum gl_access_qualifier)0),
             std::vector<unsigned>({1, 1, 1, 1}));
}

TEST_F(nir_lower_explicit_io_test, ssbo_load_whole_access)
{
   options.bounded_ssbo_loads_whole_access = true;
   EXPECT_EQ(lower_ssbo_vec4_load((enum gl_access_qualifier)0), std::vector<unsigned>({4}));
}

TEST_F(nir_lower_explicit_io_test, ssbo_load_whole_access_per_component)
{
   options.bounded_ssbo_loads_whole_access = true;
   EXPECT_EQ(lower_ssbo_vec4_load(ACCESS_ROBUST_PER_COMPONENT),
             std::vector<unsigned>({1, 1, 1, 1}));
}

TEST_F(nir_lower_explicit_io_test, in_bounds_64bit_array_index_widens)
{
   nir_def *base = nir_load_local_invocation_index(b);
   base = nir_u2u64(b, base);
   nir_def *idx = nir_u2u64(b, nir_load_local_invocation_index(b));
   const struct glsl_type *elem_type = glsl_uint_type();
   const struct glsl_type *arr_type = glsl_array_type(elem_type, 0, 210);
   nir_deref_instr *ptr = nir_build_deref_cast(b, base, nir_var_mem_ssbo, arr_type, 210);
   nir_deref_instr *arr = nir_build_deref_array(b, ptr, idx);
   arr->arr.in_bounds = true;
   nir_load_deref(b, arr);

   nir_lower_explicit_io(b->shader, nir_var_mem_ssbo,
                         nir_address_format_64bit_global);

   bool saw_64bit_mul = false;
   bool saw_32bit_mul = false;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_imul || alu->op == nir_op_amul) {
            if (alu->def.bit_size == 64)
               saw_64bit_mul = true;
            else if (alu->def.bit_size == 32)
               saw_32bit_mul = true;
         }
      }
   }
   EXPECT_TRUE(saw_64bit_mul);
   EXPECT_FALSE(saw_32bit_mul);
}
