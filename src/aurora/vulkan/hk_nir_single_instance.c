/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A vertex shader often hands the instance index, or an offset made from it, to
 * the fragment shader as a flat varying that selects per-instance constants.
 * In a draw of one instance that varying is zero for every vertex. The fragment
 * shader can then use the constant instead, which makes the constant buffer
 * loads that depend on it uniform.
 */

#include "hk_nir_single_instance.h"

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"

/* One bit for every component of a generic varying, or 0 if untracked. */
static uint64_t
hk_varying_bit(unsigned location, unsigned component)
{
   if (location < VARYING_SLOT_VAR0 ||
       location >= VARYING_SLOT_VAR0 + HK_SINGLE_INSTANCE_SLOTS ||
       component >= 4)
      return 0;

   return BITFIELD64_BIT((location - VARYING_SLOT_VAR0) * 4 + component);
}

static bool
hk_const_is_zero(nir_const_value v, unsigned bit_size)
{
   return nir_const_value_as_uint(v, bit_size) == 0;
}

/* Evaluate an expression of constants and the instance index for instance zero.
 * budget bounds the visits, as operands can be shared. */
static bool
hk_eval_first_instance(nir_scalar s, unsigned float_controls, unsigned *budget,
                       nir_const_value *out)
{
   if (*budget == 0)
      return false;
   --*budget;

   memset(out, 0, sizeof(*out));
   if (nir_scalar_is_const(s)) {
      *out = nir_scalar_as_const_value(s);
      return true;
   }
   if (nir_scalar_is_intrinsic(s))
      return nir_scalar_intrinsic_op(s) == nir_intrinsic_load_instance_id;
   if (!nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   const nir_op_info *info = &nir_op_infos[op];
   if (info->output_size != 0)
      return false;

   nir_const_value src[NIR_ALU_MAX_INPUTS];
   nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
   bool zero[NIR_ALU_MAX_INPUTS] = {false};
   bool all_known = true;
   unsigned bit_size =
      nir_alu_type_get_type_size(info->output_type) ? 0 : s.def->bit_size;
   for (unsigned i = 0; i < info->num_inputs; ++i) {
      if (info->input_sizes[i] != 0)
         return false;

      const nir_scalar chased = nir_scalar_chase_alu_src(s, i);
      const bool known =
         hk_eval_first_instance(chased, float_controls, budget, &src[i]);
      zero[i] = known && hk_const_is_zero(src[i], chased.def->bit_size);
      srcs[i] = &src[i];
      all_known &= known;
      if (!bit_size && !nir_alu_type_get_type_size(info->input_types[i]))
         bit_size = chased.def->bit_size;
   }

   if (all_known) {
      nir_eval_const_opcode(op, out, NULL, 1, bit_size ? bit_size : 32, srcs,
                            float_controls);
      return true;
   }

   /* Zero whatever the unknown operands are. *out is zero already. */
   switch (op) {
   case nir_op_imul:
   case nir_op_amul:
   case nir_op_iand:
      return zero[0] || zero[1];
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
      return zero[0];
   case nir_op_bcsel:
      return zero[1] && zero[2];
   default:
      return false;
   }
}

uint64_t
hk_nir_single_instance_zero_outputs(nir_shader *vs)
{
   assert(vs->info.stage == MESA_SHADER_VERTEX);

   uint64_t written = 0, other = 0;
   nir_foreach_function_impl(impl, vs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;

            const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            const nir_src *offset = nir_get_io_offset_src(intr);
            const nir_def *value = intr->src[0].ssa;
            const bool direct =
               nir_src_is_const(*offset) && value->bit_size <= 32;
            const unsigned first =
               sem.location + (direct ? nir_src_as_uint(*offset) : 0);
            const unsigned count = direct ? 1 : sem.num_slots;

            u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
               unsigned budget = 64;
               nir_const_value v;
               const bool zero =
                  direct && !sem.high_16bits &&
                  hk_eval_first_instance(
                     nir_scalar_resolved(intr->src[0].ssa, c),
                     vs->info.float_controls_execution_mode, &budget, &v) &&
                  hk_const_is_zero(v, value->bit_size);

               for (unsigned i = 0; i < count; ++i) {
                  const uint64_t bit = hk_varying_bit(
                     first + i, nir_intrinsic_component(intr) + c);
                  written |= bit;
                  if (!zero)
                     other |= bit;
               }
            }
         }
      }
   }

   return written & ~other;
}

/* The bit of a flat input that agx_nir_lower_interpolation() turned into a
 * coefficient load whose two flat words are all that the shader reads. */
static uint64_t
hk_flat_input_bit(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_coefficients_agx ||
       nir_intrinsic_interp_mode(intr) != INTERP_MODE_FLAT ||
       !nir_src_is_const(intr->src[0]) ||
       (nir_def_components_read(&intr->def) & BITFIELD_BIT(0)))
      return 0;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   return sem.high_16bits
             ? 0
             : hk_varying_bit(sem.location + nir_src_as_uint(intr->src[0]),
                              nir_intrinsic_component(intr));
}

static bool
hk_gather_flat_input(UNUSED nir_builder *b, nir_intrinsic_instr *intr,
                     void *data)
{
   uint64_t *mask = data;
   *mask |= hk_flat_input_bit(intr);
   return false;
}

uint64_t
hk_nir_flat_inputs(nir_shader *fs)
{
   assert(fs->info.stage == MESA_SHADER_FRAGMENT);

   uint64_t mask = 0;
   nir_shader_intrinsics_pass(fs, hk_gather_flat_input, nir_metadata_all,
                              &mask);
   return mask;
}

static bool
hk_fold_flat_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint64_t *zero = data;
   if (!(hk_flat_input_bit(intr) & *zero))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_zero(b, intr->def.num_components,
                                            intr->def.bit_size));
   return true;
}

bool
hk_nir_fold_zero_flat_inputs(nir_shader *fs, uint64_t zero)
{
   assert(fs->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_intrinsics_pass(fs, hk_fold_flat_input,
                                     nir_metadata_control_flow, &zero);
}
