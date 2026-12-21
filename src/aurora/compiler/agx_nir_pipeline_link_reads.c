/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/* Issue the next node read alongside the first payload read. In the original
 * loop the first use of the link immediately waits for a scalar device load.
 * There must be no synchronization, mutation or other way out of the loop
 * between the new issue point and the original one.
 */
static bool
read_only_walk(nir_loop *loop, nir_block *exit)
{
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (block->cf_node.parent->type == nir_cf_node_loop &&
          block->cf_node.parent != &loop->cf_node)
         return false;
      nir_foreach_instr(i, block) {
         switch (i->type) {
         case nir_instr_type_alu:
         case nir_instr_type_load_const:
         case nir_instr_type_phi:
            break;
         case nir_instr_type_jump:
            if (block != exit || nir_instr_as_jump(i)->type != nir_jump_break)
               return false;
            break;
         case nir_instr_type_tex:
            if (nir_instr_as_tex(i)->is_sparse)
               return false;
            break;
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(i);
            if (intr->intrinsic == nir_intrinsic_load_preamble)
               break;
            if (intr->intrinsic != nir_intrinsic_load_agx)
               return false;
            const unsigned access = nir_intrinsic_access(intr);
            const unsigned need = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                  ACCESS_CAN_SPECULATE;
            if ((access & need) != need ||
                (access & (ACCESS_VOLATILE | ACCESS_COHERENT)))
               return false;
            break;
         }
         default:
            return false;
         }
      }
   }

   return true;
}

static nir_def *
walk_load(nir_builder *b, nir_intrinsic_instr *read, nir_def *addr)
{
   nir_intrinsic_instr *copy =
      nir_instr_as_intrinsic(nir_instr_clone(b->shader, &read->instr));
   copy->src[1] = nir_src_for_ssa(addr);
   nir_builder_instr_insert(b, &copy->instr);
   return &copy->def;
}

static nir_def *
word_offset(nir_builder *b, nir_def *index)
{
   return nir_imadshl_agx(b, nir_imm_int(b, 0), nir_imm_int(b, 1),
                          index, nir_imm_int(b, 2));
}

static bool
walk_block(nir_builder *b, nir_block *header)
{
   nir_loop *loop = nir_cf_node_as_loop(header->cf_node.parent);
   if (nir_loop_has_continue_construct(loop) ||
       nir_block_num_preds(header) != 2)
      return false;

   nir_block *last = nir_loop_last_block(loop);
   if (last == header || last->successors[0] != header ||
       !nir_block_is_reachable(last) ||
       !exec_list_is_empty(&last->instr_list))
      return false;

   /* The latch continues exactly when the extracted next index is nonzero. */
   nir_cf_node *end = nir_cf_node_prev(&last->cf_node);
   if (end->type != nir_cf_node_if)
      return false;

   nir_if *exit_if = nir_cf_node_as_if(end);
   nir_block *exit = nir_if_first_then_block(exit_if);
   if (!nir_block_ends_in_break(exit))
      return false;

   nir_alu_instr *eq = nir_src_as_alu(exit_if->condition);
   if (!eq || eq->op != nir_op_ieq || !nir_src_is_const(eq->src[1].src) ||
       nir_alu_src_as_uint(eq->src[1]) != 0)
      return false;

   nir_alu_instr *link = nir_src_as_alu(eq->src[0].src);
   if (!link || link->op != nir_op_ushr || !nir_src_is_const(link->src[1].src) ||
       link->def.bit_size != 32 || link->def.num_components != 1 ||
       link->instr.block == header ||
       &link->instr.block->cf_node != nir_cf_node_prev(end))
      return false;

   nir_alu_instr *gate = nir_src_as_alu(link->src[0].src);
   if (!gate || gate->op != nir_op_bounds_lt_agx ||
       gate->def.num_components != 1 || gate->instr.block != header)
      return false;

   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   if (pre->successors[0] != header)
      return false;

   nir_intrinsic_instr *read = nir_src_as_intrinsic(gate->src[0].src);
   if (!read || read->intrinsic != nir_intrinsic_load_agx ||
       read->instr.block != header || read->def.bit_size != 32 ||
       read->def.num_components != 1 || gate->src[1].src.ssa != read->src[1].ssa ||
       nir_def_instr(read->src[0].ssa)->block != pre)
      return false;

   /* The byte address is index << 2. Keep the exact 32-bit arithmetic and
    * the original comparison against the byte limit on every iteration.
    */
   nir_alu_instr *offset = nir_src_as_alu(read->src[1]);
   if (!offset || offset->op != nir_op_imadshl_agx ||
       offset->instr.block != header || offset->def.num_components != 1 ||
       offset->def.bit_size != 32 ||
       !nir_src_is_const(offset->src[0].src) ||
       nir_alu_src_as_uint(offset->src[0]) != 0 ||
       !nir_src_is_const(offset->src[1].src) ||
       nir_alu_src_as_uint(offset->src[1]) != 1 ||
       !nir_src_is_const(offset->src[3].src) ||
       nir_alu_src_as_uint(offset->src[3]) != 2)
      return false;

   nir_phi_instr *phi = nir_src_as_phi(offset->src[2].src);
   if (!phi || phi->instr.block != header || phi->def.num_components != 1 ||
       phi->def.bit_size != 32 ||
       nir_phi_get_src_from_block(phi, last)->src.ssa != &link->def)
      return false;

   nir_instr *field = NULL;
   for (nir_instr *i = nir_instr_next(&gate->instr); i; i = nir_instr_next(i)) {
      if (i->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(i)->intrinsic == nir_intrinsic_load_agx) {
         field = i;
         break;
      }
   }
   if (!field || !read_only_walk(loop, exit))
      return false;

   nir_def *start = nir_phi_get_src_from_block(phi, pre)->src.ssa;
   b->cursor = nir_after_block(pre);
   nir_def *first = walk_load(b, read, word_offset(b, start));

   /* The successor of the terminal node is never visited. Re-read the
    * current word in terminating lanes so we touch no additional addresses.
    */
   b->cursor = nir_after_instr(field);
   nir_def *next = nir_ushr_imm(b, &gate->def, nir_alu_src_as_uint(link->src[1]));
   nir_def *addr = nir_bcsel(b, nir_ieq_imm(b, next, 0), &offset->def,
                             word_offset(b, next));
   nir_def *ahead = walk_load(b, read, addr);
   nir_def_rewrite_uses(&link->def, next);

   nir_phi_instr *data = nir_phi_instr_create(b->shader);
   nir_def_init(&data->instr, &data->def, 1, 32);
   nir_phi_instr_add_src(data, pre, first);
   nir_phi_instr_add_src(data, last, ahead);
   nir_instr_insert(nir_before_block(header), &data->instr);
   nir_def_rewrite_uses(&read->def, &data->def);
   return true;
}

bool
agx_nir_pipeline_link_reads(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   /* Limit the extra loop-carried state and entry loads. Larger programs
    * with repeated walks can lose a register tier or rematerialize loads.
    */
   nir_block *headers[2];
   unsigned count = 0;
   nir_foreach_block(block, impl) {
      nir_cf_node *parent = block->cf_node.parent;
      if (parent->type != nir_cf_node_loop ||
          nir_loop_first_block(nir_cf_node_as_loop(parent)) != block)
         continue;
      if (count == ARRAY_SIZE(headers))
         return false;
      headers[count++] = block;
   }

   if (!count)
      return false;

   nir_metadata_require(impl, nir_metadata_dominance);
   bool progress = false;
   for (unsigned i = 0; i < count; ++i)
      progress |= walk_block(&b, headers[i]);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}
