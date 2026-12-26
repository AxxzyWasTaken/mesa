/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/*
 * Texture feedback can carry a selected footprint through a sequence
 * of optional layers. Each layer replaces the result for the whole subgroup:
 *
 *    if (enabled) g = pick ? min(abs(ddx(x)), abs(ddy(x))) : g;
 *
 * Carry x through the same selects and phis, then compute the footprint once
 * at its use. This works because every lane in a quad picks the same layer.
 * The initial +0 is its own footprint. Keep the texture operations, their
 * explicit gradients and the subgroup operations where they were.
 */
struct gradient {
   nir_alu_instr *min, *abs[2];
   nir_intrinsic_instr *d[2];
};

static bool
match_gradient(nir_def *value, struct gradient *g, const struct gradient *ref)
{
   g->min = nir_def_as_alu_or_null(value);
   if (!g->min || g->min->op != nir_op_fmin_agx || value->num_components != 1 ||
       value->bit_size != 32 || !list_is_singular(&value->uses) ||
       (ref && g->min->fp_math_ctrl != ref->min->fp_math_ctrl))
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_alu_instr *abs = nir_src_as_alu(g->min->src[i].src);
      if (!abs || abs->op != nir_op_fabs || abs->def.num_components != 1 ||
          !list_is_singular(&abs->def.uses))
         return false;

      nir_intrinsic_instr *d = nir_src_as_intrinsic(abs->src[0].src);
      if (!d || d->def.num_components != 1 || d->def.bit_size != 32 ||
          d->instr.block->divergent ||
          (d->intrinsic != (i ? nir_intrinsic_ddy : nir_intrinsic_ddx) &&
           d->intrinsic !=
              (i ? nir_intrinsic_ddy_coarse : nir_intrinsic_ddx_coarse) &&
           d->intrinsic !=
              (i ? nir_intrinsic_ddy_fine : nir_intrinsic_ddx_fine)))
         return false;

      /* Reuse the last pair, so only earlier pairs may have other users
       * (e.g. a textureGrad sharing the first sample's derivatives). */
      if (d->src[0].ssa->bit_size != 32 || d->src[0].ssa->num_components != 1 ||
          (!ref && !list_is_singular(&d->def.uses)) ||
          (ref && (d->intrinsic != ref->d[i]->intrinsic ||
                   nir_intrinsic_fp_math_ctrl(d) !=
                      nir_intrinsic_fp_math_ctrl(ref->d[i]) ||
                   abs->fp_math_ctrl != ref->abs[i]->fp_math_ctrl)))
         return false;

      g->abs[i] = abs;
      g->d[i] = d;
   }

   return g->d[0]->src[0].ssa == g->d[1]->src[0].ssa;
}

static bool
sink_gradient(nir_src *use)
{
   struct gradient last;
   /* Bound the walk and keep all edits pending until the seed is known. */
   struct {
      nir_src *src;
      nir_def *coord;
   } updates[64];
   unsigned count = 0, private_pairs = 0;
   nir_def *value = use->ssa;

   while (nir_def_is_phi(value)) {
      nir_phi_instr *phi = nir_def_as_phi(value);
      nir_block *block = phi->instr.block;
      nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
      if (count == ARRAY_SIZE(updates) || !prev ||
          prev->type != nir_cf_node_if || exec_list_length(&phi->srcs) != 2 ||
          block->cf_node.parent->type != nir_cf_node_function ||
          nir_src_is_divergent(&nir_cf_node_as_if(prev)->condition) ||
          list_length(&value->uses) != (count ? 2 : 1))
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
      } else if (!nir_src_is_const(*keep)) {
         return false;
      }

      struct gradient g;
      if (!match_gradient(update->ssa, &g, count ? &last : NULL))
         return false;
      if (!count)
         last = g;
      if (list_is_singular(&g.d[0]->def.uses) &&
          list_is_singular(&g.d[1]->def.uses))
         private_pairs++;

      updates[count].src = update;
      updates[count].coord = g.d[0]->src[0].ssa;
      ++count;
      value = keep->ssa;
   }

   /* Sinking can add work if no layer is enabled. Require at least three
    * pairs to disappear, ignoring derivatives shared with texture samples. */
   if (private_pairs < 4 || !nir_def_is_const(value) ||
       nir_def_as_load_const(value)->value[0].u32 != 0)
      return false;

   /* No intermediate has a consumer outside the chain. Change just the
    * incoming values, retaining the original branch and select polarity. */
   for (unsigned i = 0; i < count; ++i)
      nir_src_rewrite(updates[i].src, updates[i].coord);

   nir_cursor before = nir_before_instr(nir_src_use_instr(use));
   for (unsigned i = 0; i < 2; ++i) {
      nir_src_rewrite(&last.d[i]->src[0], use->ssa);
      nir_instr_move(before, &last.d[i]->instr);
      nir_instr_move(before, &last.abs[i]->instr);
   }
   nir_instr_move(before, &last.min->instr);
   nir_src_rewrite(use, &last.min->def);
   return true;
}

bool
agx_nir_opt_selected_gradient(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_FRAGMENT ||
       shader->info.fs.uses_discard)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_metadata_require(impl, nir_metadata_divergence);
   bool progress = false;

   nir_foreach_block(block, impl) {
      if (block->divergent)
         continue;

      nir_foreach_phi(phi, block) {
         if (phi->def.num_components != 1 || phi->def.bit_size != 32 ||
             !list_is_singular(&phi->def.uses))
            continue;

         nir_src *use = list_first_entry(&phi->def.uses, nir_src, use_link);
         if (nir_src_is_if(use))
            continue;
         nir_instr *instr = nir_src_use_instr(use);
         if (instr->type == nir_instr_type_phi || instr->block->divergent)
            continue;

         nir_cf_node *parent = instr->block->cf_node.parent;
         while (parent->type == nir_cf_node_if)
            parent = parent->parent;
         if (parent->type == nir_cf_node_function)
            progress |= sink_gradient(use);
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}
