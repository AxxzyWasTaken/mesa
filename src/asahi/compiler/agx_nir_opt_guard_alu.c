/* SPDX-License-Identifier: MIT */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/* Walk backwards from one select input. Only move a producer once all
 * consumers are in the arm. Shared expressions stay in the original block,
 * as do all loads, subgroup operations and other non-ALU instructions.
 */
static bool
private_to_arm(nir_def *def, nir_instr **arm, unsigned count)
{
   if (nir_def_is_unused(def))
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      unsigned i = 0;
      while (i < count && arm[i] != nir_src_use_instr(use))
         ++i;
      if (i == count)
         return false;
   }
   return true;
}

static bool
guard_arm(nir_builder *b, nir_alu_instr *sel, unsigned side)
{
   nir_def *value = sel->src[side].src.ssa;
   nir_instr *root = nir_def_instr(value);
   if (value->num_components != 1 || !value->divergent ||
       root->block != sel->instr.block || root->type != nir_instr_type_alu ||
       !list_is_singular(&value->uses))
      return false;

   nir_instr *arm[48] = {root};
   unsigned count = 1, cost = 0;
   bool reciprocal = false;
   unsigned budget = 96;
   for (nir_instr *i = nir_instr_prev(root); i && budget && count < ARRAY_SIZE(arm);
        i = nir_instr_prev(i), --budget) {
      if (i->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(i);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
          !private_to_arm(&alu->def, arm, count))
         continue;

      arm[count++] = i;
      reciprocal |= alu->op == nir_op_frcp || alu->op == nir_op_frsq;
      cost += alu->op == nir_op_ffma || alu->op == nir_op_fmul ||
              alu->op == nir_op_fadd;
   }

   /* Only pay for control flow around a substantial dependent FP chain. */
   if (!reciprocal || cost < 16)
      return false;

   b->cursor = nir_before_instr(&sel->instr);
   nir_if *nif = nir_push_if(b, sel->src[0].src.ssa);
   nir_block *dest = side == 1 ? nir_if_first_then_block(nif)
                               : nir_if_first_else_block(nif);
   while (count)
      nir_instr_move(nir_after_block(dest), arm[--count]);
   nir_pop_if(b, nif);

   nir_def *result = nir_if_phi(b, sel->src[1].src.ssa, sel->src[2].src.ssa);
   nir_def_rewrite_uses(&sel->def, result);
   nir_instr_remove(&sel->instr);
   return true;
}

bool
agx_nir_opt_guard_alu(nir_shader *shader)
{
   nir_shader_preserve_all_metadata(shader);
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_metadata_require(impl, nir_metadata_divergence);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block_safe(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;

         nir_alu_instr *sel = nir_instr_as_alu(instr);
         if (sel->op != nir_op_bcsel || sel->def.num_components != 1 ||
             sel->def.bit_size != 32 || sel->src[0].src.ssa->num_components != 1 ||
             sel->src[1].src.ssa->num_components != 1 ||
             sel->src[2].src.ssa->num_components != 1 ||
             nir_src_is_divergent(&sel->src[0].src))
            continue;

         if (guard_arm(&b, sel, 1) || guard_arm(&b, sel, 2)) {
            progress = true;
            break;
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_none);
}
