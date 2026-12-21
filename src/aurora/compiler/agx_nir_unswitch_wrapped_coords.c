/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

static bool
is_wrapped_coord(nir_alu_instr *sel)
{
   nir_alu_instr *sub = nir_src_as_alu(sel->src[2].src);
   if (!sub || sub->op != nir_op_fadd)
      return false;
   nir_alu_instr *neg = nir_src_as_alu(sub->src[1].src);
   if (!neg || neg->op != nir_op_fneg)
      return false;
   nir_alu_instr *floor = nir_src_as_alu(neg->src[0].src);
   if (!floor || floor->op != nir_op_ffloor ||
       floor->src[0].src.ssa != sub->src[0].src.ssa)
      return false;
   nir_alu_instr *mul = nir_src_as_alu(sub->src[0].src);
   return mul && mul->op == nir_op_fmul &&
          mul->src[0].src.ssa == sel->src[1].src.ssa;
}

static bool
is_coord_mode(nir_alu_instr *test)
{
   if (test->op != nir_op_ine || test->def.num_components != 1 ||
       test->def.bit_size != 1 || !nir_src_is_const(test->src[1].src))
      return false;
   nir_intrinsic_instr *mode = nir_src_as_intrinsic(test->src[0].src);
   if (!mode || mode->intrinsic != nir_intrinsic_load_preamble)
      return false;

   unsigned wrapped = 0;
   nir_foreach_use_including_if(src, &test->def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *i = nir_src_use_instr(src);
      if (i->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *sel = nir_instr_as_alu(i);
      if (sel->op != nir_op_bcsel || sel->def.num_components != 1 ||
          src != &sel->src[0].src)
         return false;
      if (i->block->cf_node.parent->type == nir_cf_node_loop &&
          is_wrapped_coord(sel))
         ++wrapped;
   }
   return wrapped >= 4;
}

/* A uniform mode can choose between full and wrapped texture coordinates
 * at every sample. Make that choice once. Both arms retain the exact
 * expression selected by the original shader, including its rounding.
 *
 * Split the entry point after its preamble comparison. Keeping all of the
 * loop and its consumers together leaves no escaping SSA values to repair.
 */
static void
specialize_coords(nir_builder *b, struct exec_list *list, nir_def *cond,
                  unsigned arm)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      nir_foreach_block_in_cf_node(block, node) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_bcsel || alu->src[0].src.ssa != cond)
               continue;

            b->cursor = nir_before_instr(instr);
            nir_alu_src src = alu->src[arm];
            nir_def_replace(&alu->def, nir_channel(b, src.src.ssa, src.swizzle[0]));
         }
      }
   }
}

bool
agx_nir_unswitch_wrapped_coords(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_instr(instr, nir_start_block(impl)) {
      if (instr->type != nir_instr_type_alu ||
          !is_coord_mode(nir_instr_as_alu(instr)))
         continue;

      /* Keep code growth bounded and avoid duplicating nested loops. */
      unsigned count = 0, loops = 0;
      nir_foreach_block(block, impl) {
         nir_cf_node *parent = block->cf_node.parent;
         if (parent->type == nir_cf_node_loop &&
             nir_loop_first_block(nir_cf_node_as_loop(parent)) == block &&
             ++loops > 1)
            return false;
         nir_foreach_instr(i, block) {
            if (++count > 800)
               return false;
            if (i->type == nir_instr_type_jump &&
                nir_instr_as_jump(i)->type != nir_jump_break)
               return false;
         }
      }

      nir_def *cond = &nir_instr_as_alu(instr)->def;
      nir_builder b = nir_builder_at(nir_after_instr(instr));
      nir_if *nif = nir_push_if(&b, cond);
      nir_pop_if(&b, nif);

      nir_cf_list list, copy;
      nir_cf_extract(&list, b.cursor, nir_after_impl(impl));
      struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
      nir_cf_list_clone(&copy, &list, &nif->cf_node, map);
      _mesa_hash_table_destroy(map, NULL);
      nir_cf_reinsert(&list, nir_before_cf_list(&nif->then_list));
      nir_cf_reinsert(&copy, nir_before_cf_list(&nif->else_list));

      specialize_coords(&b, &nif->then_list, cond, 1);
      specialize_coords(&b, &nif->else_list, cond, 2);
      return nir_progress(true, impl, nir_metadata_none);
   }

   return false;
}
