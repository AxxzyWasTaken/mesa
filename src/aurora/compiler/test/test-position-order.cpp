/* SPDX-License-Identifier: MIT */
#include <array>
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include "agx_compile.h"
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
}

static float
position_value(nir_scalar s, nir_def *world, const std::array<nir_def *, 3> &u,
               float x, const std::array<float, 3> &v)
{
   s = nir_scalar_chase_movs(s);
   if (s.def == world) return x;
   for (unsigned i = 0; i < u.size(); i++) if (s.def == u[i]) return v[i];
   if (nir_scalar_is_const(s)) {
      uint32_t bits = nir_scalar_as_uint(s); float f;
      std::memcpy(&f, &bits, 4); return f;
   }
   if (!nir_scalar_is_alu(s)) { ADD_FAILURE(); return 0; }
   auto src = [&](unsigned i) { return position_value(
      nir_scalar_chase_alu_src(s, i), world, u, x, v); };
   switch (nir_scalar_alu_op(s)) {
   case nir_op_fadd: return src(0) + src(1);
   case nir_op_fmul: return src(0) * src(1);
   case nir_op_ffma: return std::fma(src(0), src(1), src(2));
   case nir_op_fneg: return -src(0);
   default: ADD_FAILURE() << nir_op_infos[nir_scalar_alu_op(s)].name; return 0;
   }
}

static void
paired_position(bool keep_varying, bool protect, std::array<float, 8> *out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "paired position order");
   nir_def *world = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
      .base = 0, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC0});
   std::array<nir_def *, 3> u = {
      agx_test_load_preamble(&b, 1, 32, 0),
      agx_test_load_preamble(&b, 1, 32, 2),
      agx_test_load_preamble(&b, 1, 32, 4)};
   nir_def *intermediate = nir_fadd(&b, nir_fadd(&b, world, u[0]), u[1]);
   nir_def *clip = nir_fadd(&b, intermediate, u[2]);
   auto *store = nir_store_output(&b, clip, nir_imm_int(&b, 0),
      .base = 0, .write_mask = 1, .component = 2,
      .src_type = nir_type_float32, .io_semantics = {.location = VARYING_SLOT_POS});
   if (keep_varying) nir_store_output(&b, intermediate, nir_imm_int(&b, 0),
      .base = 1, .write_mask = 1, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0});
   nir_def *unrelated = nir_fadd(&b, u[0], u[1]);
   nir_store_output(&b, unrelated, nir_imm_int(&b, 0),
      .base = 2, .write_mask = 1, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR1});
   if (protect) {
      ASSERT_TRUE(agx_nir_preserve_position_order(b.shader));
      EXPECT_FALSE(agx_nir_preserve_position_order(b.shader));
      EXPECT_TRUE(nir_alu_instr_no_reassoc(nir_def_as_alu(clip)));
      EXPECT_TRUE(nir_alu_instr_no_transform(nir_def_as_alu(clip)));
      EXPECT_FALSE(nir_alu_instr_no_contract(nir_def_as_alu(clip)));
      EXPECT_FALSE(nir_alu_instr_no_reassoc(nir_def_as_alu(unrelated)));
   }
   nir_divergence_analysis(b.shader);
   nir_opt_reassociate_loop(b.shader, (nir_reassociate_options)(
      nir_reassociate_scalar_math | nir_reassociate_cse_heuristic |
      nir_reassociate_loop_invariant));
   const std::array<float, 3> values = {1.23e-5f, -6.7e-6f, 64.43448638916016f};
   for (unsigned i = 0; i < out->size(); i++) {
      float x = -63.93449f + float(i) * 0.01879f;
      (*out)[i] = position_value(nir_get_scalar(store->src[0].ssa, 0), world, u, x, values);
      if (protect) {
         EXPECT_EQ((*out)[i], ((x + values[0]) + values[1]) + values[2]);
      }
   }
   nir_validate_shader(b.shader, "position order");
   ralloc_free(b.shader);
}

TEST(PositionOrder, SamePositionWithLiveVaryingKeepsIdenticalRounding)
{
   std::array<float, 8> depth, color, protected_depth, protected_color;
   paired_position(false, false, &depth);
   paired_position(true, false, &color);
   paired_position(false, true, &protected_depth);
   paired_position(true, true, &protected_color);
   EXPECT_NE(depth, color);
   EXPECT_EQ(protected_depth, protected_color);
}

TEST(PositionOrder, KeepsMultiplyAddContractionAvailable)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "position contraction");
   nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *z = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *product = nir_fmul(&b, x, y);
   nir_def *value = nir_fadd(&b, product, z);
   auto *store = nir_store_output(&b, value, nir_imm_int(&b, 0),
      .base = 0, .write_mask = 1, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS});
   ASSERT_TRUE(agx_nir_preserve_position_order(b.shader));
   EXPECT_FALSE(nir_alu_instr_no_contract(nir_def_as_alu(product)));
   EXPECT_FALSE(nir_alu_instr_no_contract(nir_def_as_alu(value)));
   nir_opt_algebraic_late(b.shader);
   EXPECT_EQ(nir_scalar_alu_op(nir_scalar_chase_movs(
      nir_get_scalar(store->src[0].ssa, 0))), nir_op_ffma);
   ralloc_free(b.shader);
}

TEST(PositionOrder, IncludesPhiControlDependencies)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "position control dependencies");
   nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *z = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *predicate_sum = nir_fadd(&b, x, y);
   nir_def *condition = nir_flt(&b, predicate_sum, z);
   nir_push_if(&b, condition);
   nir_def *then_value = nir_fadd(&b, x, z);
   nir_push_else(&b, NULL);
   nir_def *else_value = nir_fadd(&b, y, z);
   nir_pop_if(&b, NULL);
   nir_def *position = nir_if_phi(&b, then_value, else_value);
   nir_def *unrelated = nir_fadd(&b, x, y);
   nir_store_output(&b, position, nir_imm_int(&b, 0),
      .base = 0, .write_mask = 1, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS});
   nir_store_output(&b, unrelated, nir_imm_int(&b, 0),
      .base = 1, .write_mask = 1, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0});

   ASSERT_TRUE(agx_nir_preserve_position_order(b.shader));
   EXPECT_TRUE(nir_alu_instr_no_reassoc(nir_def_as_alu(predicate_sum)));
   EXPECT_TRUE(nir_alu_instr_no_reassoc(nir_def_as_alu(then_value)));
   EXPECT_TRUE(nir_alu_instr_no_reassoc(nir_def_as_alu(else_value)));
   EXPECT_FALSE(nir_alu_instr_no_reassoc(nir_def_as_alu(unrelated)));
   EXPECT_FALSE(nir_alu_instr_no_contract(nir_def_as_alu(predicate_sum)));
   EXPECT_FALSE(agx_nir_preserve_position_order(b.shader));
   nir_validate_shader(b.shader, "position phi control dependencies");
   ralloc_free(b.shader);
}

TEST(PositionOrder, TracesPreIODerefAndTempVariables)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "position pre-io derefs");
   nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *z = agx_test_load_preamble(&b, 1, 32, 4);

   nir_variable *tmp_arr = nir_local_variable_create(
      b.impl, glsl_array_type(glsl_float_type(), 2, 0), "tmp_arr");
   nir_deref_instr *arr_deref = nir_build_deref_var(&b, tmp_arr);

   nir_def *idx_sum = nir_fadd(&b, x, y);
   nir_def *idx = nir_iand_imm(&b, nir_f2u32(&b, idx_sum), 1);
   nir_def *arr_val = nir_fadd(&b, x, z);
   nir_store_deref(&b, nir_build_deref_array(&b, arr_deref, idx), arr_val, 0x1);
   nir_def *loaded =
      nir_load_deref(&b, nir_build_deref_array(&b, arr_deref, idx));
   nir_def *pos_z = nir_fadd(&b, loaded, y);
   nir_def *unrelated = nir_fadd(&b, y, z);

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   nir_variable *out_var = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_float_type(), "out_var");
   out_var->data.location = VARYING_SLOT_VAR0;

   nir_store_var(&b, out_pos,
                 nir_vec4(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f),
                          pos_z, nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_store_var(&b, out_var, unrelated, 0x1);

   /* Match hk_preprocess_nir_internal() state before agx_preprocess_nir_*():
    * shader outputs are written to function_temp shadows and copied out via
    * copy_deref. */
   nir_lower_io_vars_to_temporaries(b.shader, b.impl, nir_var_shader_out);
   nir_lower_global_vars_to_local(b.shader);

   ASSERT_TRUE(agx_nir_preserve_position_order(b.shader));
   EXPECT_FALSE(agx_nir_preserve_position_order(b.shader));

   nir_def *defs[] = {pos_z, arr_val, idx_sum};
   for (nir_def *def : defs) {
      nir_alu_instr *alu = nir_def_as_alu(def);
      EXPECT_TRUE(nir_alu_instr_no_reassoc(alu));
      EXPECT_TRUE(nir_alu_instr_no_transform(alu));
      EXPECT_FALSE(nir_alu_instr_no_contract(alu));
   }
   EXPECT_FALSE(nir_alu_instr_no_reassoc(nir_def_as_alu(unrelated)));
   EXPECT_FALSE(nir_alu_instr_no_transform(nir_def_as_alu(unrelated)));

   nir_validate_shader(b.shader, "position pre-io derefs");
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

TEST(PositionOrder, PerMemberStructOnlyMarksPositionMember)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "position per-member struct");
   nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *z = agx_test_load_preamble(&b, 1, 32, 4);

   glsl_struct_field fields[2] = {
      glsl_struct_field(glsl_vec4_type(), "gl_Position"),
      glsl_struct_field(glsl_float_type(), "gl_PointSize"),
   };
   fields[0].location = VARYING_SLOT_POS;
   fields[1].location = VARYING_SLOT_PSIZ;
   const struct glsl_type *per_vertex_type =
      glsl_struct_type(fields, 2, "gl_PerVertex", false);
   nir_variable *per_vertex = nir_variable_create(
      b.shader, nir_var_shader_out, per_vertex_type, "gl_PerVertex");
   per_vertex->num_members = 2;
   per_vertex->members =
      rzalloc_array(b.shader, nir_variable::nir_variable_data, 2);
   per_vertex->members[0].mode = nir_var_shader_out;
   per_vertex->members[0].location = VARYING_SLOT_POS;
   per_vertex->members[1].mode = nir_var_shader_out;
   per_vertex->members[1].location = VARYING_SLOT_PSIZ;

   nir_def *pos_sum = nir_fadd(&b, x, y);
   nir_def *psiz_sum = nir_fadd(&b, y, z);
   nir_deref_instr *root = nir_build_deref_var(&b, per_vertex);
   nir_store_deref(
      &b, nir_build_deref_struct(&b, root, 0),
      nir_vec4(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f), pos_sum,
               nir_imm_float(&b, 1.0f)),
      0xf);
   nir_store_deref(&b, nir_build_deref_struct(&b, root, 1), psiz_sum, 0x1);

   ASSERT_TRUE(agx_nir_preserve_position_order(b.shader));
   EXPECT_FALSE(agx_nir_preserve_position_order(b.shader));
   EXPECT_TRUE(nir_alu_instr_no_reassoc(nir_def_as_alu(pos_sum)));
   EXPECT_TRUE(nir_alu_instr_no_transform(nir_def_as_alu(pos_sum)));
   EXPECT_FALSE(nir_alu_instr_no_reassoc(nir_def_as_alu(psiz_sum)));
   EXPECT_FALSE(nir_alu_instr_no_transform(nir_def_as_alu(psiz_sum)));

   nir_validate_shader(b.shader, "position per-member struct");
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

TEST(PositionOrder, IncludesLoopExitControlDependencies)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "position loop control");
   nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *z = agx_test_load_preamble(&b, 1, 32, 4);

   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_store_var(&b, acc, x, 0x1);

   nir_loop *loop = nir_push_loop(&b);
   nir_def *cur = nir_load_var(&b, acc);
   nir_def *exit_sum = nir_fadd(&b, cur, y);
   nir_break_if(&b, nir_flt(&b, exit_sum, z));
   nir_def *step = nir_fadd(&b, cur, z);
   nir_store_var(&b, acc, step, 0x1);
   nir_pop_loop(&b, loop);

   nir_def *pos = nir_load_var(&b, acc);
   nir_def *unrelated = nir_fadd(&b, y, z);

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   nir_variable *out_var = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_float_type(), "out_var");
   out_var->data.location = VARYING_SLOT_VAR0;

   nir_store_var(&b, out_pos,
                 nir_vec4(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f),
                          pos, nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_store_var(&b, out_var, unrelated, 0x1);
   nir_lower_vars_to_ssa(b.shader);

   ASSERT_TRUE(agx_nir_preserve_position_order(b.shader));
   EXPECT_FALSE(agx_nir_preserve_position_order(b.shader));
   EXPECT_TRUE(nir_alu_instr_no_reassoc(nir_def_as_alu(exit_sum)));
   EXPECT_TRUE(nir_alu_instr_no_transform(nir_def_as_alu(exit_sum)));
   EXPECT_TRUE(nir_alu_instr_no_reassoc(nir_def_as_alu(step)));
   EXPECT_TRUE(nir_alu_instr_no_transform(nir_def_as_alu(step)));
   EXPECT_FALSE(nir_alu_instr_no_reassoc(nir_def_as_alu(unrelated)));

   nir_validate_shader(b.shader, "position loop control");
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

static uint32_t
float_bits(float f)
{
   uint32_t bits;
   std::memcpy(&bits, &f, sizeof(bits));
   return bits;
}

static float
eval_deref_inputs(nir_scalar s, const std::array<float, 5> &vals)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      uint32_t bits = nir_scalar_as_uint(s);
      float f;
      std::memcpy(&f, &bits, sizeof(f));
      return f;
   }
   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
      if (intr->intrinsic == nir_intrinsic_load_deref) {
         nir_variable *var =
            nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
         if (var) {
            int idx = var->data.location - VERT_ATTRIB_GENERIC0;
            if (idx >= 0 && (size_t)idx < vals.size())
               return vals[idx];
         }
      }
      ADD_FAILURE() << nir_intrinsic_infos[intr->intrinsic].name;
      return 0.0f;
   }
   if (!nir_scalar_is_alu(s)) {
      ADD_FAILURE();
      return 0.0f;
   }
   auto src = [&](unsigned i) {
      return eval_deref_inputs(nir_scalar_chase_alu_src(s, i), vals);
   };
   switch (nir_scalar_alu_op(s)) {
   case nir_op_fadd: return src(0) + src(1);
   case nir_op_fmul: return src(0) * src(1);
   case nir_op_ffma: return std::fma(src(0), src(1), src(2));
   case nir_op_fneg: return -src(0);
   default:
      ADD_FAILURE() << nir_op_infos[nir_scalar_alu_op(s)].name;
      return 0.0f;
   }
}

static void
expect_tree_position_flags(nir_scalar s, bool expect_protected)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   unsigned valid = nir_op_valid_fp_math_ctrl(
      alu->op, nir_fp_no_reassoc | nir_fp_no_transform);
   if (valid) {
      if (expect_protected) {
         EXPECT_EQ(alu->fp_math_ctrl & valid, valid);
         EXPECT_FALSE(nir_alu_instr_no_contract(alu));
      } else {
         EXPECT_EQ(alu->fp_math_ctrl & valid, 0u);
      }
   }
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      expect_tree_position_flags(nir_scalar_chase_alu_src(s, i),
                                 expect_protected);
}

static nir_intrinsic_instr *
find_store_deref_by_location(nir_shader *nir, int location)
{
   nir_intrinsic_instr *found = nullptr;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_deref)
               continue;
            nir_variable *var =
               nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
            if (var && var->data.mode == nir_var_shader_out &&
                var->data.location == location) {
               EXPECT_EQ(found, nullptr);
               found = intr;
            }
         }
      }
   }
   return found;
}

static uint32_t
run_preprocess_paired_position(bool keep_varying, bool protect_before)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "preprocess position order");
   std::array<nir_def *, 5> in;
   for (unsigned i = 0; i < in.size(); i++) {
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_shader_in, glsl_float_type(), "in");
      var->data.location = VERT_ATTRIB_GENERIC0 + i;
      in[i] = nir_load_var(&b, var);
   }

   /* ((a * b) + (c * d)) + e hits nir_opt_algebraic's is_used_once-gated
    * fadd(fadd(fmul, fmul), non_fmul) -> fadd(fadd(fmul, non_fmul), fmul)
    * reassociation in the single-use G-buffer VS unless protected first. */
   nir_def *mid = nir_fadd(&b, nir_fmul(&b, in[0], in[1]),
                           nir_fmul(&b, in[2], in[3]));
   nir_def *pos_z = nir_fadd(&b, mid, in[4]);

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, out_pos,
                 nir_vec4(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f),
                          pos_z, nir_imm_float(&b, 1.0f)),
                 0xf);

   if (keep_varying) {
      nir_variable *out_mid = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_float_type(), "out_mid");
      out_mid->data.location = VARYING_SLOT_VAR0;
      nir_store_var(&b, out_mid, mid, 0x1);
   }

   nir_def *unrelated = nir_fadd(
      &b, nir_fadd(&b, nir_fmul(&b, in[0], in[3]), nir_fmul(&b, in[2], in[1])),
      in[4]);
   nir_variable *out_unrel = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_float_type(), "out_unrelated");
   out_unrel->data.location = VARYING_SLOT_VAR1;
   nir_store_var(&b, out_unrel, unrelated, 0x1);

   nir_lower_io_vars_to_temporaries(b.shader, b.impl, nir_var_shader_out);
   nir_lower_global_vars_to_local(b.shader);

   if (protect_before) {
      EXPECT_TRUE(agx_nir_preserve_position_order(b.shader));
      EXPECT_FALSE(agx_nir_preserve_position_order(b.shader));
   }

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G17P);
   nir_validate_shader(b.shader, "preprocess position order");

   nir_intrinsic_instr *pos_store =
      find_store_deref_by_location(b.shader, VARYING_SLOT_POS);
   nir_intrinsic_instr *unrel_store =
      find_store_deref_by_location(b.shader, VARYING_SLOT_VAR1);
   EXPECT_NE(pos_store, nullptr);
   EXPECT_NE(unrel_store, nullptr);

   const std::array<float, 5> vals = {1.25f, 5.0e-7f, 1.5f, 4.0e-7f, 16.0f};
   uint32_t pos_bits = 0;
   if (pos_store) {
      nir_scalar pos_z_scalar = nir_get_scalar(pos_store->src[1].ssa, 2);
      if (protect_before)
         expect_tree_position_flags(pos_z_scalar, true);
      pos_bits = float_bits(eval_deref_inputs(pos_z_scalar, vals));
   }
   if (unrel_store) {
      nir_scalar unrel_scalar = nir_get_scalar(unrel_store->src[1].ssa, 0);
      expect_tree_position_flags(unrel_scalar, false);
   }

   ralloc_free(b.shader);
   return pos_bits;
}

TEST(PositionOrder, PreprocessNativePreservesOrderAcrossUseCounts)
{
   glsl_type_singleton_init_or_ref();
   const float expected =
      ((1.25f * 5.0e-7f) + (1.5f * 4.0e-7f)) + 16.0f;
   const uint32_t expected_bits = float_bits(expected);

   uint32_t unprotected_gbuf = run_preprocess_paired_position(false, false);
   uint32_t unprotected_fwd = run_preprocess_paired_position(true, false);
   uint32_t protected_gbuf = run_preprocess_paired_position(false, true);
   uint32_t protected_fwd = run_preprocess_paired_position(true, true);

   EXPECT_NE(unprotected_gbuf, unprotected_fwd);
   EXPECT_EQ(protected_gbuf, expected_bits);
   EXPECT_EQ(protected_fwd, expected_bits);
   glsl_type_singleton_decref();
}
