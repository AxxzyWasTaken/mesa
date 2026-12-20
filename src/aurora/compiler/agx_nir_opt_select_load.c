/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
#include "nir.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"

/*
 * Select the address/index/coordinate, not the loaded data.
 *
 * A shader that picks one of several equally addressable records -- poly's
 * geometry rasterization shader chooses which emitted vertex it shades, and
 * every one of its varyings sits at the same offset within each candidate --
 * lowers to a select over a pair of loads or explicit-LOD texture fetches:
 *
 *    a = load_agx(base, index_a)
 *    b = load_agx(base, index_b)
 *    r = bcsel(c, b, a)
 *
 * Both loads are issued, both results are staged, and one of each pair is
 * thrown away. Selecting the address/index/coordinate instead issues one load
 * and stages one result:
 *
 *    r = load_agx(base, bcsel(c, index_b, index_a))
 *
 * The saving is both memory/texture bandwidth and register pressure: a sixteen
 * varying transform feedback capture stages thirty-two vec4 loads at once,
 * which does not fit the AGX3B register file and spills. Selecting the index
 * halves the staged data and the live index count. A chain of selects -- one
 * per candidate vertex -- collapses to a single load, because rewriting the
 * innermost select leaves the one above it with a load on both sides.
 *
 * Also handles:
 *  - load_agx / load_constant_agx differing in base pointer (same index), or
 *    both base and index for multi-channel loads when both inputs die;
 *  - reorderable load_shared differing in offset;
 *  - same-block explicit-LOD derivative-free texture fetches (txf, txf_ms,
 *    txl, non-implicit tg4) differing only in coord/lod/comparator/ms_index
 *    with identical resource handles and no intervening barrier/store;
 *  - avoiding load duplication when BOTH input loads have surviving other uses.
 */

static nir_intrinsic_instr *
reorderable_load(nir_scalar s)
{
   nir_instr *parent = nir_def_instr(s.def);

   if (parent->type != nir_instr_type_intrinsic)
      return NULL;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);

   if (intr->intrinsic == nir_intrinsic_load_constant_agx)
      return intr;

   if ((intr->intrinsic == nir_intrinsic_load_agx ||
        intr->intrinsic == nir_intrinsic_load_shared) &&
       (nir_intrinsic_access(intr) & ACCESS_CAN_REORDER) &&
       !(nir_intrinsic_access(intr) &
         (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
      return intr;

   return NULL;
}

static bool
def_used_only_by_matching_bcsel(nir_def *def, nir_scalar cond,
                                const nir_def *other, bool is_true_side,
                                unsigned depth)
{
   if (depth > 2)
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *ualu = nir_instr_as_alu(user);
      if (nir_op_is_vec_or_mov(ualu->op)) {
         if (!def_used_only_by_matching_bcsel(&ualu->def, cond, other,
                                              is_true_side, depth + 1))
            return false;
         continue;
      }
      if (ualu->op != nir_op_bcsel)
         return false;
      nir_alu_src *asrc = container_of(use, nir_alu_src, src);
      unsigned src_idx = asrc - ualu->src;
      if (src_idx != (is_true_side ? 1u : 2u))
         return false;
      for (unsigned c = 0; c < ualu->def.num_components; ++c) {
         nir_scalar uc =
            nir_get_scalar(ualu->src[0].src.ssa, ualu->src[0].swizzle[c]);
         if (!nir_scalar_equal(uc, cond))
            return false;
         nir_scalar partner = nir_scalar_resolved(
            ualu->src[is_true_side ? 2 : 1].src.ssa,
            ualu->src[is_true_side ? 2 : 1].swizzle[c]);
         if (partner.def != other)
            return false;
      }
   }

   return true;
}

static bool
same_load_shape(const nir_intrinsic_instr *a, const nir_intrinsic_instr *b)
{
   if (a->intrinsic != b->intrinsic ||
       a->def.num_components != b->def.num_components ||
       a->def.bit_size != b->def.bit_size ||
       a->src[0].ssa->bit_size != b->src[0].ssa->bit_size ||
       nir_intrinsic_base(a) != nir_intrinsic_base(b) ||
       nir_intrinsic_access(a) != nir_intrinsic_access(b))
      return false;

   if (a->intrinsic == nir_intrinsic_load_shared) {
      return nir_intrinsic_align_mul(a) == nir_intrinsic_align_mul(b) &&
             nir_intrinsic_align_offset(a) == nir_intrinsic_align_offset(b);
   }

   return a->src[1].ssa->bit_size == b->src[1].ssa->bit_size &&
          nir_intrinsic_format(a) == nir_intrinsic_format(b) &&
          nir_intrinsic_sign_extend(a) == nir_intrinsic_sign_extend(b);
}

static bool
tex_src_selectable(nir_tex_src_type type)
{
   switch (type) {
   case nir_tex_src_coord:
   case nir_tex_src_lod:
   case nir_tex_src_comparator:
   case nir_tex_src_ms_index:
      return true;
   default:
      return false;
   }
}

static bool
same_selectable_tex(const nir_tex_instr *a, const nir_tex_instr *b)
{
   if (a->op != b->op || nir_tex_instr_has_implicit_derivative(a))
      return false;

   switch (a->op) {
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_txl:
   case nir_texop_tg4:
      break;
   default:
      return false;
   }

   if (a->sampler_dim != b->sampler_dim || a->dest_type != b->dest_type ||
       a->def.num_components != b->def.num_components ||
       a->def.bit_size != b->def.bit_size || a->num_srcs != b->num_srcs ||
       a->coord_components != b->coord_components ||
       a->is_array != b->is_array || a->is_shadow != b->is_shadow ||
       a->is_new_style_shadow != b->is_new_style_shadow ||
       a->is_sparse != b->is_sparse || a->component != b->component ||
       a->array_is_lowered_cube != b->array_is_lowered_cube ||
       a->is_gather_implicit_lod != b->is_gather_implicit_lod ||
       a->skip_helpers != b->skip_helpers ||
       memcmp(a->tg4_offsets, b->tg4_offsets, sizeof(a->tg4_offsets)) != 0 ||
       a->texture_non_uniform != b->texture_non_uniform ||
       a->sampler_non_uniform != b->sampler_non_uniform ||
       a->texture_2_non_uniform != b->texture_2_non_uniform ||
       a->sampler_2_non_uniform != b->sampler_2_non_uniform ||
       a->embedded_sampler != b->embedded_sampler ||
       a->embedded_sampler_2 != b->embedded_sampler_2 ||
       a->can_speculate != b->can_speculate ||
       a->input_attachment_index != b->input_attachment_index ||
       a->input_attachment_depth != b->input_attachment_depth ||
       a->input_attachment_stencil != b->input_attachment_stencil ||
       a->texture_index != b->texture_index ||
       a->texture_array_size != b->texture_array_size ||
       a->sampler_index != b->sampler_index ||
       a->backend_flags != b->backend_flags)
      return false;

   unsigned diff_count = 0;
   for (unsigned i = 0; i < a->num_srcs; ++i) {
      if (a->src[i].src_type != b->src[i].src_type)
         return false;
      if (a->src[i].src.ssa == b->src[i].src.ssa)
         continue;
      if (!tex_src_selectable(a->src[i].src_type))
         return false;
      if (a->src[i].src.ssa->num_components !=
             b->src[i].src.ssa->num_components ||
          a->src[i].src.ssa->bit_size != b->src[i].src.ssa->bit_size)
         return false;
      if (++diff_count > 2)
         return false;
   }

   return diff_count >= 1;
}

static bool
block_range_has_sync_or_store(nir_instr *start, nir_instr *end)
{
   for (nir_instr *i = nir_instr_next(start); i && i != end;
        i = nir_instr_next(i)) {
      if (i->type == nir_instr_type_call || i->type == nir_instr_type_cmat_call)
         return true;
      if (i->type == nir_instr_type_intrinsic &&
          !(nir_intrinsic_infos[nir_instr_as_intrinsic(i)->intrinsic].flags &
            NIR_INTRINSIC_CAN_ELIMINATE))
         return true;
   }
   return false;
}

static bool
try_opt_select_tex(nir_builder *b, nir_alu_instr *alu, nir_scalar cond,
                   nir_scalar t, nir_scalar f, const unsigned *swizzle,
                   unsigned components)
{
   nir_instr *it = nir_def_instr(t.def);
   nir_instr *if_ = nir_def_instr(f.def);
   if (it->type != nir_instr_type_tex || if_->type != nir_instr_type_tex ||
       it == if_)
      return false;

   if (it->block != alu->instr.block || if_->block != alu->instr.block)
      return false;

   nir_tex_instr *tex_t = nir_instr_as_tex(it);
   nir_tex_instr *tex_f = nir_instr_as_tex(if_);
   if (!same_selectable_tex(tex_t, tex_f))
      return false;

   /* Strictly require both texture fetches to die so we turn 2 fetches into 1,
    * and never move across a store, atomic, barrier, or discard/demote. */
   if (!def_used_only_by_matching_bcsel(&tex_t->def, cond, &tex_f->def, true,
                                        0) ||
       !def_used_only_by_matching_bcsel(&tex_f->def, cond, &tex_t->def, false,
                                        0))
      return false;

   if (block_range_has_sync_or_store(&tex_t->instr, &alu->instr) ||
       block_range_has_sync_or_store(&tex_f->instr, &alu->instr))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *c = nir_channel(b, cond.def, cond.comp);
   nir_tex_instr *cloned =
      nir_instr_as_tex(nir_instr_clone(b->shader, &tex_t->instr));

   for (unsigned i = 0; i < cloned->num_srcs; ++i) {
      if (tex_t->src[i].src.ssa != tex_f->src[i].src.ssa) {
         nir_def *sel_src =
            nir_bcsel(b, c, tex_t->src[i].src.ssa, tex_f->src[i].src.ssa);
         cloned->src[i].src = nir_src_for_ssa(sel_src);
      }
   }

   nir_builder_instr_insert(b, &cloned->instr);
   nir_def_replace(&alu->def, nir_swizzle(b, &cloned->def, swizzle, components));
   return true;
}

static bool
opt_select_load(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_bcsel)
      return false;

   const unsigned components = alu->def.num_components;
   nir_scalar cond = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   nir_scalar t = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   nir_scalar f = nir_scalar_resolved(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
   if (t.comp != f.comp)
      return false;

   unsigned swizzle[NIR_MAX_VEC_COMPONENTS] = {t.comp};

   /* One address/index/coord is selected for the whole vector, so every
    * component must agree on the condition and read the same component of each
    * load.
    */
   for (unsigned c = 1; c < components; ++c) {
      nir_scalar tc =
         nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[c]);
      nir_scalar fc =
         nir_scalar_resolved(alu->src[2].src.ssa, alu->src[2].swizzle[c]);

      if (alu->src[0].swizzle[c] != cond.comp || tc.def != t.def ||
          fc.def != f.def || tc.comp != fc.comp)
         return false;

      swizzle[c] = tc.comp;
   }

   if (try_opt_select_tex(b, alu, cond, t, f, swizzle, components))
      return true;

   nir_intrinsic_instr *load_t = reorderable_load(t);
   nir_intrinsic_instr *load_f = reorderable_load(f);

   if (!load_t || !load_f || load_t == load_f || !same_load_shape(load_t, load_f))
      return false;

   const bool t_dies = def_used_only_by_matching_bcsel(
      &load_t->def, cond, &load_f->def, true, 0);
   const bool f_dies = def_used_only_by_matching_bcsel(
      &load_f->def, cond, &load_t->def, false, 0);
   /* Never emit a 3rd load when both original loads have surviving uses. */
   if (!t_dies && !f_dies)
      return false;

   if (load_t->intrinsic == nir_intrinsic_load_shared) {
      if (load_t->src[0].ssa == load_f->src[0].ssa)
         return false;
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *off = nir_bcsel(b, nir_channel(b, cond.def, cond.comp),
                               load_t->src[0].ssa, load_f->src[0].ssa);
      nir_def *load = nir_load_shared(
         b, load_t->def.num_components, load_t->def.bit_size, off,
         .base = nir_intrinsic_base(load_t),
         .access = nir_intrinsic_access(load_t),
         .align_mul = nir_intrinsic_align_mul(load_t),
         .align_offset = nir_intrinsic_align_offset(load_t));
      nir_def_replace(&alu->def, nir_swizzle(b, load, swizzle, components));
      return true;
   }

   const bool diff_base = load_t->src[0].ssa != load_f->src[0].ssa;
   const bool diff_idx = load_t->src[1].ssa != load_f->src[1].ssa;
   if (!diff_base && !diff_idx)
      return false;
   if (diff_base && diff_idx &&
       (!t_dies || !f_dies || load_t->def.num_components < 2))
      return false;

   /* Both loads dominate the select, so a base/index selected here does too. */
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *c = nir_channel(b, cond.def, cond.comp);

   nir_def *base = diff_base
                      ? nir_bcsel(b, c, load_t->src[0].ssa, load_f->src[0].ssa)
                      : load_t->src[0].ssa;
   nir_def *index = diff_idx
                       ? nir_bcsel(b, c, load_t->src[1].ssa, load_f->src[1].ssa)
                       : load_t->src[1].ssa;

   nir_def *load =
      load_t->intrinsic == nir_intrinsic_load_constant_agx
         ? nir_load_constant_agx(b, load_t->def.num_components,
                                 load_t->def.bit_size, base, index,
                                 .access = nir_intrinsic_access(load_t),
                                 .base = nir_intrinsic_base(load_t),
                                 .format = nir_intrinsic_format(load_t),
                                 .sign_extend = nir_intrinsic_sign_extend(load_t))
         : nir_load_agx(b, load_t->def.num_components, load_t->def.bit_size,
                        base, index,
                        .access = nir_intrinsic_access(load_t),
                        .base = nir_intrinsic_base(load_t),
                        .format = nir_intrinsic_format(load_t),
                        .sign_extend = nir_intrinsic_sign_extend(load_t));

   nir_def_replace(&alu->def, nir_swizzle(b, load, swizzle, components));
   return true;
}

bool
agx_nir_opt_select_load(nir_shader *shader)
{
   return nir_shader_alu_pass(shader, opt_select_load,
                              nir_metadata_control_flow, NULL);
}
