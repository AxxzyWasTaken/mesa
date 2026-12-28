/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "nir.h"
#include "nir_builder.h"

/*
 * Fuse the multiply-adds of Invariant outputs.
 *
 * D3D translation layers decorate every position with Invariant, so
 * nir_propagate_invariant() makes all arithmetic a position depends on exact.
 * That forbids fusing, although the application allows it: NoContraction is on
 * almost none of these instructions. A matrix row then takes seven instructions
 * instead of four, and so on through skinning and wind animation.
 *
 * Invariance only asks that shaders computing the same expression get the same
 * bits. Fusing keeps that promise if the choice of what to fuse follows from
 * the expression alone. nir_opt_algebraic cannot be used for that, since it
 * looks at the other users of a product. The rule here is
 *
 *    x + c  ->  ffma_weak(a, b, c)   where x = +-(a * b) and c is no product
 *
 * which does not depend on
 *
 *  - other users of the product, such as a varying only the color pass has,
 *  - the order of the operands, which D3D compilers do not keep stable,
 *  - where the operands come from, such as another constant buffer slot,
 *  - how the values are grouped in vectors and variables.
 *
 * For the same reason a sum of two products stays as it is. Either could be
 * fused with different results, and nothing about the expression says which.
 *
 * Exact ffma_weak is always fused by agx_nir_lower_ffma_weak(), like the matrix
 * products of SPIR-V, which spirv_to_nir() builds from ffma_weak.
 *
 * NoContraction and Invariant look the same after nir_propagate_invariant(), so
 * this has to run before it. The driver's later call has nothing left to do.
 */

/* nir_instr::pass_flags of arithmetic that must not be contracted */
#define KEEP BITFIELD_BIT(0)

struct product {
   nir_scalar a, b;
   bool negate;
   unsigned fp_math_ctrl;
};

static bool
match_product(nir_scalar s, struct product *p)
{
   *p = (struct product){0};

   for (;;) {
      s = nir_scalar_chase_movs(s);
      if (!nir_scalar_is_alu(s))
         return false;

      nir_alu_instr *alu = nir_def_as_alu(s.def);
      if (alu->instr.pass_flags & KEEP)
         return false;

      p->fp_math_ctrl |= alu->fp_math_ctrl;

      if (alu->op == nir_op_fmul) {
         p->a = nir_scalar_chase_alu_src(s, 0);
         p->b = nir_scalar_chase_alu_src(s, 1);
         return true;
      }

      if (alu->op != nir_op_fneg)
         return false;

      p->negate = !p->negate;
      s = nir_scalar_chase_alu_src(s, 0);
   }
}

static bool
contract(nir_builder *b, nir_alu_instr *add, UNUSED void *data)
{
   if ((add->op != nir_op_fadd && add->op != nir_op_fsub) ||
       add->def.bit_size != 32 || !nir_alu_instr_no_contract(add) ||
       (add->instr.pass_flags & KEEP))
      return false;

   nir_scalar comps[NIR_MAX_VEC_COMPONENTS];
   const unsigned nr = add->def.num_components;
   bool progress = false;

   b->cursor = nir_before_instr(&add->instr);

   for (unsigned c = 0; c < nr; ++c) {
      const nir_scalar s = nir_get_scalar(&add->def, c);
      nir_scalar src[2] = {
         nir_scalar_chase_alu_src(s, 0),
         nir_scalar_chase_alu_src(s, 1),
      };
      struct product p[2];
      const bool is_product[2] = {
         match_product(src[0], &p[0]),
         match_product(src[1], &p[1]),
      };

      /* Vectors are fused by component, as if the shader was scalar */
      if (is_product[0] == is_product[1]) {
         comps[c] = s;
         continue;
      }

      const unsigned i = is_product[1];
      const bool sub = add->op == nir_op_fsub;
      b->fp_math_ctrl = add->fp_math_ctrl | p[i].fp_math_ctrl;

      nir_def *x = nir_mov_scalar(b, p[i].a);
      nir_def *y = nir_mov_scalar(b, p[i].b);
      nir_def *z = nir_mov_scalar(b, src[!i]);

      if (p[i].negate != (sub && i == 1))
         x = nir_fneg(b, x);
      if (sub && i == 0)
         z = nir_fneg(b, z);

      comps[c] = nir_get_scalar(nir_ffma_weak(b, x, y, z), 0);
      progress = true;
   }

   if (!progress)
      return false;

   /* Components that stay read the old sum, so replace the other uses only */
   b->cursor = nir_after_instr(&add->instr);
   nir_def *vec = nir_vec_scalars(b, comps, nr);
   nir_def_rewrite_uses_after(&add->def, vec);
   return true;
}

bool
agx_nir_contract_invariant(nir_shader *nir)
{
   bool invariant = false, invariant_temp = false;

   nir_foreach_variable_in_shader(var, nir) {
      if (var->data.mode == nir_var_shader_temp)
         invariant_temp |= var->data.invariant;
      else
         invariant |= var->data.invariant;
   }

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_function_temp_variable(var, impl)
         invariant_temp |= var->data.invariant;
   }

   if (!invariant && !invariant_temp) {
      nir_shader_preserve_all_metadata(nir);
      return false;
   }

   bool progress = false;

   /* Look through variables, unless that loses a decoration */
   if (!invariant_temp) {
      NIR_PASS(progress, nir, nir_lower_global_vars_to_local);
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
   }

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            const bool keep =
               instr->type == nir_instr_type_alu &&
               nir_alu_instr_no_contract(nir_instr_as_alu(instr));
            instr->pass_flags = keep ? KEEP : 0;
         }
      }
   }

   /* Not NIR_PASS, which may clone the shader and lose the flags */
   progress |= nir_propagate_invariant(nir, false);
   progress |=
      nir_shader_alu_pass(nir, contract, nir_metadata_control_flow, NULL);
   return progress;
}
