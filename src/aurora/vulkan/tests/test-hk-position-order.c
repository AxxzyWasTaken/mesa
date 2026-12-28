/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that hk_preprocess_nir_internal() preserves gl_Position evaluation
 * order before agx_preprocess_nir_*() runs nir_opt_algebraic(), so a
 * G-buffer/depth VS and a forward/velocity VS that exports a shared
 * intermediate as a varying evaluate gl_Position identically across AGX2 and
 * AGX3 targets while leaving unrelated varyings and non-vertex stages
 * unmarked.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

static uint32_t
float_bits(float f)
{
   uint32_t bits;
   memcpy(&bits, &f, sizeof(bits));
   return bits;
}

static float
eval_deref_inputs(nir_scalar s, const float vals[5])
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      uint32_t bits = nir_scalar_as_uint(s);
      float f;
      memcpy(&f, &bits, sizeof(f));
      return f;
   }
   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
      CHECK(intr->intrinsic == nir_intrinsic_load_deref);
      nir_variable *var =
         nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
      CHECK(var != NULL);
      int idx = var->data.location - VERT_ATTRIB_GENERIC0;
      CHECK(idx >= 0 && idx < 5);
      return vals[idx];
   }
   CHECK(nir_scalar_is_alu(s));
   nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_fadd:
      return eval_deref_inputs(nir_scalar_chase_alu_src(s, 0), vals) +
             eval_deref_inputs(nir_scalar_chase_alu_src(s, 1), vals);
   case nir_op_fmul:
      return eval_deref_inputs(nir_scalar_chase_alu_src(s, 0), vals) *
             eval_deref_inputs(nir_scalar_chase_alu_src(s, 1), vals);
   case nir_op_ffma:
      return fmaf(eval_deref_inputs(nir_scalar_chase_alu_src(s, 0), vals),
                  eval_deref_inputs(nir_scalar_chase_alu_src(s, 1), vals),
                  eval_deref_inputs(nir_scalar_chase_alu_src(s, 2), vals));
   case nir_op_fneg:
      return -eval_deref_inputs(nir_scalar_chase_alu_src(s, 0), vals);
   default:
      fprintf(stderr, "unexpected ALU op: %s\n", nir_op_infos[op].name);
      abort();
   }
}

static void
check_tree_position_flags(nir_scalar s, bool expect_protected,
                          unsigned *fp_ops)
{
   s = nir_scalar_chase_movs(s);
   if (nir_def_is_phi(s.def)) {
      nir_foreach_phi_src(src, nir_def_as_phi(s.def)) {
         check_tree_position_flags(nir_get_scalar(src->src.ssa, s.comp),
                                   expect_protected, fp_ops);
      }
      return;
   }
   if (!nir_scalar_is_alu(s))
      return;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   unsigned valid = nir_op_valid_fp_math_ctrl(
      alu->op, nir_fp_no_reassoc | nir_fp_no_transform);
   if (valid) {
      (*fp_ops)++;
      if (expect_protected) {
         CHECK((alu->fp_math_ctrl & valid) == valid);
         CHECK(!nir_alu_instr_no_contract(alu));
      } else {
         CHECK((alu->fp_math_ctrl & valid) == 0);
      }
   }
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      check_tree_position_flags(nir_scalar_chase_alu_src(s, i),
                                expect_protected, fp_ops);
   }
}

static nir_intrinsic_instr *
find_store_deref_by_location(nir_shader *nir, int location)
{
   nir_intrinsic_instr *found = NULL;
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
               CHECK(found == NULL);
               found = intr;
            }
         }
      }
   }
   return found;
}

static uint32_t
run_paired_vs(enum agx_chip chip, bool keep_varying)
{
   struct hk_physical_device pdev = {
      .dev.chip = chip,
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "hk_paired_vs");
   nir_def *in[5];
   for (unsigned i = 0; i < 5; i++) {
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_shader_in, glsl_float_type(), "in");
      var->data.location = VERT_ATTRIB_GENERIC0 + (int)i;
      in[i] = nir_load_var(&b, var);
   }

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

   /* Disjoint single-use varying with the same reassociation shape: must stay
    * unmarked and still get reassociated by nir_opt_algebraic(). */
   nir_def *unrelated = nir_fadd(
      &b, nir_fadd(&b, nir_fmul(&b, in[0], in[3]), nir_fmul(&b, in[2], in[1])),
      in[4]);
   nir_variable *out_unrel = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_float_type(), "out_unrelated");
   out_unrel->data.location = VARYING_SLOT_VAR1;
   nir_store_var(&b, out_unrel, unrelated, 0x1);

   hk_preprocess_nir_internal(&pdev.vk, b.shader);
   nir_validate_shader(b.shader, "after hk_preprocess_nir_internal");

   CHECK(!agx_nir_preserve_position_order(b.shader));

   nir_intrinsic_instr *pos_store =
      find_store_deref_by_location(b.shader, VARYING_SLOT_POS);
   nir_intrinsic_instr *unrel_store =
      find_store_deref_by_location(b.shader, VARYING_SLOT_VAR1);
   CHECK(pos_store != NULL);
   CHECK(unrel_store != NULL);

   const float vals[5] = {1.25f, 5.0e-7f, 1.5f, 4.0e-7f, 16.0f};
   nir_scalar pos_z_scalar = nir_get_scalar(pos_store->src[1].ssa, 2);
   nir_scalar unrel_scalar = nir_get_scalar(unrel_store->src[1].ssa, 0);

   unsigned pos_fp_ops = 0;
   unsigned unrel_fp_ops = 0;
   check_tree_position_flags(pos_z_scalar, true, &pos_fp_ops);
   check_tree_position_flags(unrel_scalar, false, &unrel_fp_ops);
   CHECK(pos_fp_ops >= 4);
   CHECK(unrel_fp_ops >= 4);

   uint32_t pos_bits = float_bits(eval_deref_inputs(pos_z_scalar, vals));
   uint32_t unrel_bits = float_bits(eval_deref_inputs(unrel_scalar, vals));
   CHECK(unrel_bits == float_bits(16.0f));

   ralloc_free(b.shader);
   return pos_bits;
}

static void
check_local_array_vs(enum agx_chip chip)
{
   struct hk_physical_device pdev = {
      .dev.chip = chip,
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "hk_local_array_vs");
   nir_def *in[5];
   for (unsigned i = 0; i < 5; i++) {
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_shader_in, glsl_float_type(), "in");
      var->data.location = VERT_ATTRIB_GENERIC0 + (int)i;
      in[i] = nir_load_var(&b, var);
   }

   nir_variable *tmp = nir_local_variable_create(
      b.impl, glsl_array_type(glsl_float_type(), 4, 0), "tmp");
   nir_deref_instr *arr = nir_build_deref_var(&b, tmp);
   for (unsigned i = 0; i < 4; i++) {
      nir_store_deref(&b, nir_build_deref_array_imm(&b, arr, i),
                      nir_imm_float(&b, 0.0f), 0x1);
   }

   nir_def *idx_w = nir_iand_imm(&b, nir_load_vertex_id(&b), 3);
   nir_def *idx_r = nir_iand_imm(&b, nir_load_instance_id(&b), 3);

   nir_def *pos_val = nir_fadd(
      &b, nir_fadd(&b, nir_fmul(&b, in[0], in[1]), nir_fmul(&b, in[2], in[3])),
      in[4]);
   nir_store_deref(&b, nir_build_deref_array(&b, arr, idx_w), pos_val, 0x1);
   nir_def *loaded = nir_load_deref(&b, nir_build_deref_array(&b, arr, idx_r));

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, out_pos,
                 nir_vec4(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f),
                          loaded, nir_imm_float(&b, 1.0f)),
                 0xf);

   hk_preprocess_nir_internal(&pdev.vk, b.shader);
   nir_validate_shader(b.shader, "after local array hk_preprocess_nir_internal");

   CHECK(!agx_nir_preserve_position_order(b.shader));

   nir_intrinsic_instr *pos_store =
      find_store_deref_by_location(b.shader, VARYING_SLOT_POS);
   CHECK(pos_store != NULL);

   unsigned fp_ops = 0;
   check_tree_position_flags(nir_get_scalar(pos_store->src[1].ssa, 2), true,
                             &fp_ops);
   CHECK(fp_ops >= 4);

   ralloc_free(b.shader);
}

static void
check_fragment_unmarked(enum agx_chip chip)
{
   struct hk_physical_device pdev = {
      .dev.chip = chip,
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "hk_frag_unmarked");
   nir_def *in[5];
   for (unsigned i = 0; i < 5; i++) {
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_shader_in, glsl_float_type(), "in");
      var->data.location = VARYING_SLOT_VAR0 + (int)i;
      var->data.interpolation = INTERP_MODE_FLAT;
      in[i] = nir_load_var(&b, var);
   }

   nir_def *val = nir_fadd(
      &b, nir_fadd(&b, nir_fmul(&b, in[0], in[1]), nir_fmul(&b, in[2], in[3])),
      in[4]);
   nir_variable *out = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_float_type(), "out_color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, val, 0x1);

   hk_preprocess_nir_internal(&pdev.vk, b.shader);
   nir_validate_shader(b.shader, "after fragment hk_preprocess_nir_internal");

   nir_intrinsic_instr *out_store =
      find_store_deref_by_location(b.shader, FRAG_RESULT_DATA0);
   CHECK(out_store != NULL);

   unsigned fp_ops = 0;
   check_tree_position_flags(nir_get_scalar(out_store->src[1].ssa, 0), false,
                             &fp_ops);
   CHECK(fp_ops >= 4);

   ralloc_free(b.shader);
}

int
main(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G13X,
      AGX_CHIP_G14G,
      AGX_CHIP_G14X,
      AGX_CHIP_G15G,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };
   const uint32_t expected_bits =
      float_bits(((1.25f * 5.0e-7f) + (1.5f * 4.0e-7f)) + 16.0f);

   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < ARRAY_SIZE(chips); i++) {
      uint32_t gbuf = run_paired_vs(chips[i], false);
      uint32_t fwd = run_paired_vs(chips[i], true);
      CHECK(gbuf == expected_bits);
      CHECK(fwd == expected_bits);
      check_local_array_vs(chips[i]);
      check_fragment_unmarked(chips[i]);
   }
   glsl_type_singleton_decref();

   printf("hk_position_order: PASS\n");
   return 0;
}
