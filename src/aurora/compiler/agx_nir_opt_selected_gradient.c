/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/*
 * Texture feedback can carry a selected footprint through a sequence
 * of optional layers (including across a convergent loop). Each layer
 * replaces the result for the whole subgroup:
 *
 *    if (enabled) g = pick ? min(abs(ddx(x)), abs(ddy(x))) : g;
 *
 * Carry x through the same selects and phis, then compute the footprint once
 * at the dominance LCA of its uses. This works because every lane in a quad
 * picks the same layer and no lane coverage update occurs between the chain
 * and the sunk footprint. The initial +0 is its own footprint. Keep the
 * texture operations, their explicit gradients and the subgroup operations
 * where they were.
 */
struct gradient {
   nir_alu_instr *min, *abs[2];
   nir_intrinsic_instr *d[2];
};

static bool
classify_deriv(nir_intrinsic_op op, unsigned *axis, unsigned *kind)
{
   switch (op) {
   case nir_intrinsic_ddx:
      *axis = 0;
      *kind = 0;
      return true;
   case nir_intrinsic_ddy:
      *axis = 1;
      *kind = 0;
      return true;
   case nir_intrinsic_ddx_coarse:
      *axis = 0;
      *kind = 1;
      return true;
   case nir_intrinsic_ddy_coarse:
      *axis = 1;
      *kind = 1;
      return true;
   case nir_intrinsic_ddx_fine:
      *axis = 0;
      *kind = 2;
      return true;
   case nir_intrinsic_ddy_fine:
      *axis = 1;
      *kind = 2;
      return true;
   default:
      return false;
   }
}

static bool
match_gradient(nir_def *value, struct gradient *g, const struct gradient *ref)
{
   g->min = nir_def_as_alu_or_null(value);
   if (!g->min || g->min->op != nir_op_fmin_agx || value->num_components != 1 ||
       value->bit_size != 32 || !list_is_singular(&value->uses) ||
       (ref && g->min->fp_math_ctrl != ref->min->fp_math_ctrl))
      return false;

   unsigned kinds[2];
   unsigned axes[2];
   nir_alu_instr *abs_arr[2];
   nir_intrinsic_instr *d_arr[2];

   for (unsigned i = 0; i < 2; ++i) {
      nir_alu_instr *abs = nir_src_as_alu(g->min->src[i].src);
      if (!abs || abs->op != nir_op_fabs || abs->def.num_components != 1 ||
          !list_is_singular(&abs->def.uses))
         return false;

      nir_intrinsic_instr *d = nir_src_as_intrinsic(abs->src[0].src);
      if (!d || d->def.num_components != 1 || d->def.bit_size != 32 ||
          d->instr.block->divergent ||
          !classify_deriv(d->intrinsic, &axes[i], &kinds[i]))
         return false;

      if (d->src[0].ssa->bit_size != 32 || d->src[0].ssa->num_components != 1)
         return false;

      abs_arr[i] = abs;
      d_arr[i] = d;
   }

   if (axes[0] == axes[1] || kinds[0] != kinds[1] ||
       d_arr[0]->src[0].ssa != d_arr[1]->src[0].ssa)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      unsigned axis = axes[i];
      g->abs[axis] = abs_arr[i];
      g->d[axis] = d_arr[i];
   }

   /* Reuse the last pair, so only earlier pairs may have other users
    * (e.g. a textureGrad sharing the first sample's derivatives). */
   for (unsigned axis = 0; axis < 2; ++axis) {
      if ((!ref && !list_is_singular(&g->d[axis]->def.uses)) ||
          (ref && (g->d[axis]->intrinsic != ref->d[axis]->intrinsic ||
                   nir_intrinsic_fp_math_ctrl(g->d[axis]) !=
                      nir_intrinsic_fp_math_ctrl(ref->d[axis]) ||
                   g->abs[axis]->fp_math_ctrl != ref->abs[axis]->fp_math_ctrl)))
         return false;
   }

   return true;
}

static bool
block_is_outside_loops(nir_block *block)
{
   nir_cf_node *parent = block->cf_node.parent;
   while (parent->type == nir_cf_node_if)
      parent = parent->parent;
   return parent->type == nir_cf_node_function;
}

static bool
loop_exits_are_convergent(nir_loop *loop)
{
   if (loop->cf_node.parent->type != nir_cf_node_function ||
       nir_loop_has_continue_construct(loop))
      return false;

   nir_cf_node *after = nir_cf_node_next(&loop->cf_node);
   if (nir_loop_first_block(loop)->divergent || !after ||
       after->type != nir_cf_node_block ||
       nir_cf_node_as_block(after)->divergent)
      return false;

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_instr *last = nir_block_last_instr(block);
      if (last && last->type == nir_instr_type_jump) {
         nir_jump_instr *jump = nir_instr_as_jump(last);
         if (jump->type == nir_jump_return || block->divergent)
            return false;
      }
   }

   return true;
}

static bool
has_sample_mask_between(nir_function_impl *impl, nir_block *first_block,
                        nir_block *lca, nir_instr *stop_before)
{
   nir_foreach_block(block, impl) {
      if (block->index < first_block->index || block->index > lca->index)
         continue;

      nir_foreach_instr(instr, block) {
         if (block == lca && instr == stop_before)
            break;
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_sample_mask_agx)
            return true;
      }
   }

   return false;
}

static bool
sink_gradient(nir_function_impl *impl, nir_phi_instr *end_phi,
              bool check_sample_mask)
{
   nir_block *end_block = end_phi->instr.block;
   nir_cf_node *chain_parent = end_block->cf_node.parent;
   nir_loop *loop = NULL;
   nir_phi_instr *hdr_phi = NULL;
   nir_block *after_loop = NULL;

   if (chain_parent->type == nir_cf_node_loop) {
      loop = nir_cf_node_as_loop(chain_parent);
      if (!loop_exits_are_convergent(loop))
         return false;

      nir_block *hdr = nir_loop_first_block(loop);
      after_loop = nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
      if (hdr->divergent || after_loop->divergent ||
          !nir_block_dominates(end_block, after_loop))
         return false;

      /* Exactly one use of end_phi must be a loop-header phi backedge. */
      nir_foreach_use_including_if(u, &end_phi->def) {
         if (nir_src_is_if(u))
            return false;
         nir_instr *instr = nir_src_use_instr(u);
         if (instr->type == nir_instr_type_phi) {
            if (hdr_phi || instr->block != hdr)
               return false;
            hdr_phi = nir_instr_as_phi(instr);
         }
      }
      if (!hdr_phi || exec_list_length(&hdr_phi->srcs) != 2)
         return false;

      /* Verify header phi takes +0.0 from outside the loop and end_phi from
       * a backedge dominated by end_block. */
      bool found_seed = false, found_backedge = false;
      nir_foreach_phi_src(ps, hdr_phi) {
         if (ps->src.ssa == &end_phi->def) {
            if (!nir_block_dominates(end_block, ps->pred))
               return false;
            found_backedge = true;
         } else if (nir_src_is_const(ps->src) &&
                    nir_src_as_uint(ps->src) == 0 &&
                    ps->pred == nir_cf_node_as_block(
                                   nir_cf_node_prev(&loop->cf_node))) {
            found_seed = true;
         }
      }
      if (!found_seed || !found_backedge)
         return false;
   } else if (chain_parent->type != nir_cf_node_function) {
      return false;
   }

   /* Collect external uses and compute their convergent dominance LCA. */
   nir_block *dom_root = loop ? after_loop : end_block;
   nir_block *lca = NULL;
   unsigned ext_uses = 0;

   nir_foreach_use_including_if(u, &end_phi->def) {
      if (nir_src_is_if(u))
         return false;
      nir_instr *instr = nir_src_use_instr(u);
      if (hdr_phi && instr == &hdr_phi->instr)
         continue;
      if (instr->type == nir_instr_type_phi || instr->block->divergent ||
          !block_is_outside_loops(instr->block) ||
          !nir_block_dominates(dom_root, instr->block))
         return false;
      lca = lca ? nir_dominance_lca(lca, instr->block) : instr->block;
      ext_uses++;
   }

   if (!ext_uses || !lca || lca->divergent || !block_is_outside_loops(lca) ||
       !nir_block_dominates(dom_root, lca))
      return false;

   /* Find the earliest external use in lca (if any) as the sink cursor. */
   nir_instr *first_in_lca = NULL;
   nir_foreach_instr(instr, lca) {
      bool uses_phi = false;
      nir_foreach_use(u, &end_phi->def) {
         if (nir_src_use_instr(u) == instr) {
            uses_phi = true;
            break;
         }
      }
      if (uses_phi) {
         first_in_lca = instr;
         break;
      }
   }

   struct gradient last;
   /* Bound the walk and keep all edits pending until the seed is known. */
   struct {
      nir_src *src;
      nir_def *coord;
   } updates[64];
   unsigned count = 0, private_pairs = 0;
   unsigned expected_uses = 0;
   nir_def *value = &end_phi->def;
   nir_block *first_chain_block = NULL;

   while (nir_def_is_phi(value) && value != (hdr_phi ? &hdr_phi->def : NULL)) {
      nir_phi_instr *phi = nir_def_as_phi(value);
      nir_block *block = phi->instr.block;
      nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
      if (count == ARRAY_SIZE(updates) || !prev ||
          prev->type != nir_cf_node_if || exec_list_length(&phi->srcs) != 2 ||
          block->cf_node.parent != chain_parent ||
          nir_src_is_divergent(&nir_cf_node_as_if(prev)->condition))
         return false;

      if (count && list_length(&value->uses) != expected_uses)
         return false;

      /* One edge keeps the preceding phi (or the initial zero), the
       * other updates it, optionally behind a uniform select. */
      nir_src *update = NULL, *keep = NULL;
      nir_foreach_phi_src(ps, phi) {
         if (nir_src_is_alu(ps->src))
            update = &ps->src;
         else
            keep = &ps->src;
      }
      if (!update || !keep)
         return false;

      nir_alu_instr *sel = nir_src_as_alu(*update);
      if (sel->op == nir_op_bcsel) {
         if (!list_is_singular(&sel->def.uses) ||
             nir_src_is_divergent(&sel->src[0].src) ||
             sel->instr.block->divergent)
            return false;

         if (sel->src[1].src.ssa == keep->ssa)
            update = &sel->src[2].src;
         else if (sel->src[2].src.ssa == keep->ssa)
            update = &sel->src[1].src;
         else
            return false;
         expected_uses = 2;
      } else {
         expected_uses = 1;
      }

      struct gradient g;
      if (!match_gradient(update->ssa, &g, count ? &last : NULL))
         return false;
      if (!count)
         last = g;
      if (list_is_singular(&g.d[0]->def.uses) &&
          list_is_singular(&g.d[1]->def.uses))
         private_pairs++;

      first_chain_block = nir_if_first_then_block(nir_cf_node_as_if(prev));
      updates[count].src = update;
      updates[count].coord = g.d[0]->src[0].ssa;
      ++count;
      value = keep->ssa;
   }

   /* Sinking can add work if no layer is enabled. Require at least four
    * private pairs to disappear, ignoring derivatives shared with texture
    * samples. */
   if (private_pairs < 4)
      return false;

   if (hdr_phi) {
      if (value != &hdr_phi->def ||
          list_length(&hdr_phi->def.uses) != expected_uses)
         return false;
      first_chain_block = nir_loop_first_block(loop);
   } else {
      if (!nir_def_is_const(value) ||
          nir_def_as_load_const(value)->value[0].u32 != 0)
         return false;
   }

   /* Reject if any coverage update (sample_mask_agx) executes between the
    * chain and the sunk derivative location. */
   if (check_sample_mask &&
       has_sample_mask_between(impl, first_chain_block, lca, first_in_lca))
      return false;

   /* No intermediate has a consumer outside the chain. Change just the
    * incoming values, retaining the original branch and select polarity. */
   for (unsigned i = 0; i < count; ++i)
      nir_src_rewrite(updates[i].src, updates[i].coord);

   nir_cursor before = first_in_lca ? nir_before_instr(first_in_lca)
                                    : nir_after_block_before_jump(lca);
   for (unsigned i = 0; i < 2; ++i) {
      nir_instr_move(before, &last.d[i]->instr);
      nir_instr_move(before, &last.abs[i]->instr);
   }
   nir_instr_move(before, &last.min->instr);

   nir_foreach_use_safe(u, &end_phi->def) {
      if (hdr_phi && nir_src_use_instr(u) == &hdr_phi->instr)
         continue;
      nir_src_rewrite(u, &last.min->def);
   }
   for (unsigned i = 0; i < 2; ++i)
      nir_src_rewrite(&last.d[i]->src[0], &end_phi->def);

   return true;
}

bool
agx_nir_opt_selected_gradient(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);

   /* Bail out if any unlowered discard/demote/terminate remains, or if
    * uses_discard is set without lowered sample_mask_agx updates. */
   bool has_sample_mask = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_demote_samples:
         case nir_intrinsic_terminate:
         case nir_intrinsic_terminate_if:
            return false;
         case nir_intrinsic_sample_mask_agx:
            has_sample_mask = true;
            break;
         default:
            break;
         }
      }
   }

   if (shader->info.fs.uses_discard && !has_sample_mask)
      return false;

   nir_metadata_require(impl, nir_metadata_divergence | nir_metadata_dominance |
                                 nir_metadata_dominance_lca |
                                 nir_metadata_block_index);
   bool progress = false;

   nir_foreach_block(block, impl) {
      if (block->divergent)
         continue;

      nir_foreach_phi(phi, block) {
         if (phi->def.num_components != 1 || phi->def.bit_size != 32 ||
             list_is_empty(&phi->def.uses))
            continue;

         progress |= sink_gradient(impl, phi, has_sample_mask);
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}
