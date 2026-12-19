/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Pair two sequential conditional texture fetches guarded by their disjunction:
 *
 *    if (c1 || c2) {
 *       if (c1) { t1 = tex(h, coord1); acc = op(acc, t1, w1); }
 *       if (c2) { t2 = tex(h, coord2); acc = op(acc, t2, w2); }
 *    }
 *
 * Bilateral denoisers and symmetric two-tap filters emit this shape inside
 * per-pixel loops. Because every control-flow boundary drains outstanding
 * texture scoreboard slots, the two fetches serialize even when both weights
 * are positive across the subgroup, and when opposite lanes take c1 vs c2 the
 * subgroup executes two separate fetches.
 *
 * Rewriting inside if (c1 || c2) to:
 *
 *    if (c1 & c2) {
 *       t1 = tex(h, coord1);
 *       t2 = tex(h, coord2);
 *       acc = op(op(acc, t1, w1), t2, w2);
 *    } else {
 *       // Exactly one of c1, c2 holds.
 *       tm = tex(h, bcsel(c1, coord1, coord2));
 *       acc = op(acc, tm, bcsel(c1, w1, w2));
 *    }
 *
 * issues both fetches back-to-back in one block on the common both-true path
 * and collapses the XOR edge path into a single texture fetch, while
 * preserving exact execution semantics (no texture fetch is speculated and
 * both texture/sampler handles remain identical).
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"

#define AGX_PAIR_COND_TEX_MAX_INSTRS 16
#define AGX_PAIR_COND_TEX_MAX_ACCUMS 8
#define AGX_PAIR_COND_TEX_MAX_REWRITES 8

/* Match c1 || c2 represented as ior(a, b) or bcsel(a, true, b). */
static bool
match_bool_or(nir_def *cond, nir_def **a_out, nir_def **b_out)
{
   if (cond->bit_size != 1 || cond->num_components != 1)
      return false;

   nir_instr *instr = nir_def_instr(cond);
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_ior) {
      nir_def *a = alu->src[0].src.ssa;
      nir_def *b = alu->src[1].src.ssa;
      if (a->bit_size != 1 || a->num_components != 1 ||
          alu->src[0].swizzle[0] != 0 ||
          b->bit_size != 1 || b->num_components != 1 ||
          alu->src[1].swizzle[0] != 0)
         return false;
      *a_out = a;
      *b_out = b;
      return true;
   }

   if (alu->op == nir_op_bcsel) {
      nir_def *c = alu->src[0].src.ssa;
      if (c->bit_size != 1 || c->num_components != 1 ||
          alu->src[0].swizzle[0] != 0)
         return false;
      if (nir_src_is_const(alu->src[1].src) &&
          nir_src_comp_as_bool(alu->src[1].src, alu->src[1].swizzle[0])) {
         nir_def *b = alu->src[2].src.ssa;
         if (b->bit_size != 1 || b->num_components != 1 ||
             alu->src[2].swizzle[0] != 0)
            return false;
         *a_out = c;
         *b_out = b;
         return true;
      }
   }

   return false;
}

static bool
cf_list_is_single_block(struct exec_list *list, nir_block **block_out)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(list),
                                      node);
   if (node->type != nir_cf_node_block)
      return false;
   *block_out = nir_cf_node_as_block(node);
   return true;
}

static bool
block_is_empty(nir_block *block)
{
   return exec_list_is_empty(&block->instr_list);
}

static bool
block_has_only_phis(nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_phi)
         return false;
   }
   return true;
}

static nir_def *
phi_src_for_block(nir_phi_instr *phi, nir_block *pred)
{
   nir_foreach_phi_src(src, phi) {
      if (src->pred == pred)
         return src->src.ssa;
   }
   return NULL;
}

static bool
tex_src_must_match(nir_tex_src_type type)
{
   switch (type) {
   case nir_tex_src_coord:
   case nir_tex_src_projector:
   case nir_tex_src_comparator:
   case nir_tex_src_bias:
   case nir_tex_src_lod:
   case nir_tex_src_min_lod:
   case nir_tex_src_ms_index:
   case nir_tex_src_ddx:
   case nir_tex_src_ddy:
   case nir_tex_src_backend1:
   case nir_tex_src_backend2:
      return false;
   default:
      /* Handles, offsets, derefs, sampler indices, plane/constant offsets must
       * be identical so we never merge distinct descriptors or non-constant
       * static offsets. */
      return true;
   }
}

static bool
tex_instrs_compatible(const nir_tex_instr *t1, const nir_tex_instr *t2,
                      nir_block *outer_entry)
{
   if (nir_tex_instr_has_implicit_derivative(t1) ||
       nir_tex_instr_has_implicit_derivative(t2))
      return false;

   if (t1->is_sparse || t2->is_sparse)
      return false;

   if (t1->op != t2->op || t1->sampler_dim != t2->sampler_dim ||
       t1->is_array != t2->is_array || t1->is_shadow != t2->is_shadow ||
       t1->is_new_style_shadow != t2->is_new_style_shadow ||
       t1->is_gather_implicit_lod != t2->is_gather_implicit_lod ||
       t1->array_is_lowered_cube != t2->array_is_lowered_cube ||
       t1->component != t2->component ||
       t1->coord_components != t2->coord_components ||
       t1->dest_type != t2->dest_type ||
       t1->texture_index != t2->texture_index ||
       t1->sampler_index != t2->sampler_index ||
       t1->texture_array_size != t2->texture_array_size ||
       t1->backend_flags != t2->backend_flags ||
       t1->can_speculate != t2->can_speculate ||
       t1->skip_helpers != t2->skip_helpers ||
       t1->embedded_sampler != t2->embedded_sampler ||
       t1->embedded_sampler_2 != t2->embedded_sampler_2 ||
       t1->texture_non_uniform != t2->texture_non_uniform ||
       t1->sampler_non_uniform != t2->sampler_non_uniform ||
       t1->texture_2_non_uniform != t2->texture_2_non_uniform ||
       t1->sampler_2_non_uniform != t2->sampler_2_non_uniform ||
       t1->input_attachment_index != t2->input_attachment_index ||
       t1->input_attachment_depth != t2->input_attachment_depth ||
       t1->input_attachment_stencil != t2->input_attachment_stencil ||
       t1->def.num_components != t2->def.num_components ||
       t1->def.bit_size != t2->def.bit_size ||
       t1->num_srcs != t2->num_srcs)
      return false;

   if (memcmp(t1->tg4_offsets, t2->tg4_offsets, sizeof(t1->tg4_offsets)) != 0)
      return false;

   /* Keep live paired tex results within a modest register footprint. */
   unsigned halves = t1->def.num_components * DIV_ROUND_UP(t1->def.bit_size, 16);
   if (halves > 8)
      return false;

   for (unsigned s = 0; s < t1->num_srcs; ++s) {
      if (t1->src[s].src_type != t2->src[s].src_type)
         return false;
      nir_def *d1 = t1->src[s].src.ssa;
      nir_def *d2 = t2->src[s].src.ssa;
      if (d1->num_components != d2->num_components ||
          d1->bit_size != d2->bit_size)
         return false;
      if (tex_src_must_match(t1->src[s].src_type)) {
         if (d1 != d2)
            return false;
      }
      /* Ensure both sources dominate the outer_if entry (or are internal
       * pre-tex instructions matched separately below). */
      (void)outer_entry;
   }

   return true;
}

static bool
def_dominates_block(nir_def *def, nir_block *block)
{
   nir_block *db = nir_def_block(def);
   return db != block && nir_block_dominates(db, block);
}

static int
find_instr_index(nir_instr *const *arr, unsigned count, const nir_def *def)
{
   for (unsigned i = 0; i < count; ++i) {
      if (nir_instr_def(arr[i]) == def)
         return (int)i;
   }
   return -1;
}

/* Build a scalar-clean select between two equal-shaped SSA defs, skipping
 * bcsel on vector components that already resolve to the same scalar. */
static nir_def *
build_scalar_clean_bcsel(nir_builder *b, nir_def *cond, nir_def *a, nir_def *c)
{
   if (a == c)
      return a;

   if (a->num_components == 1)
      return nir_bcsel(b, cond, a, c);

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < a->num_components; ++i) {
      nir_scalar sa = nir_scalar_resolved(a, i);
      nir_scalar sc = nir_scalar_resolved(c, i);
      if (nir_scalar_equal(sa, sc)) {
         comps[i] = (sa.def->num_components == 1 && sa.comp == 0)
                       ? sa.def
                       : nir_channel(b, sa.def, sa.comp);
      } else {
         nir_def *da = (sa.def->num_components == 1 && sa.comp == 0)
                          ? sa.def
                          : nir_channel(b, sa.def, sa.comp);
         nir_def *dc = (sc.def->num_components == 1 && sc.comp == 0)
                          ? sc.def
                          : nir_channel(b, sc.def, sc.comp);
         comps[i] = nir_bcsel(b, cond, da, dc);
      }
   }
   return nir_vec(b, comps, a->num_components);
}

static nir_tex_instr *
clone_tex_with_srcs(nir_builder *b, const nir_tex_instr *orig,
                    nir_def *const *srcs)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, orig->num_srcs);
   tex->op = orig->op;
   tex->sampler_dim = orig->sampler_dim;
   tex->is_array = orig->is_array;
   tex->is_shadow = orig->is_shadow;
   tex->is_new_style_shadow = orig->is_new_style_shadow;
   tex->is_sparse = orig->is_sparse;
   tex->is_gather_implicit_lod = orig->is_gather_implicit_lod;
   tex->array_is_lowered_cube = orig->array_is_lowered_cube;
   tex->component = orig->component;
   tex->coord_components = orig->coord_components;
   tex->dest_type = orig->dest_type;
   tex->texture_index = orig->texture_index;
   tex->sampler_index = orig->sampler_index;
   tex->texture_array_size = orig->texture_array_size;
   memcpy(tex->tg4_offsets, orig->tg4_offsets, sizeof(tex->tg4_offsets));
   tex->backend_flags = orig->backend_flags;
   tex->can_speculate = orig->can_speculate;
   tex->skip_helpers = orig->skip_helpers;
   tex->embedded_sampler = orig->embedded_sampler;
   tex->embedded_sampler_2 = orig->embedded_sampler_2;
   tex->texture_non_uniform = orig->texture_non_uniform;
   tex->sampler_non_uniform = orig->sampler_non_uniform;
   tex->texture_2_non_uniform = orig->texture_2_non_uniform;
   tex->sampler_2_non_uniform = orig->sampler_2_non_uniform;
   tex->input_attachment_index = orig->input_attachment_index;
   tex->input_attachment_depth = orig->input_attachment_depth;
   tex->input_attachment_stencil = orig->input_attachment_stencil;

   for (unsigned s = 0; s < orig->num_srcs; ++s)
      tex->src[s] = nir_tex_src_for_ssa(orig->src[s].src_type, srcs[s]);

   nir_def_init(&tex->instr, &tex->def, orig->def.num_components,
                orig->def.bit_size);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static nir_def *
clone_alu_with_srcs(nir_builder *b, const nir_alu_instr *orig,
                    nir_def *const *srcs, const bool *zero_swizzle)
{
   unsigned num_inputs = nir_op_infos[orig->op].num_inputs;
   nir_alu_instr *alu = nir_alu_instr_create(b->shader, orig->op);
   alu->fp_math_ctrl = orig->fp_math_ctrl;
   alu->no_signed_wrap = orig->no_signed_wrap;
   alu->no_unsigned_wrap = orig->no_unsigned_wrap;
   for (unsigned s = 0; s < num_inputs; ++s) {
      alu->src[s].src = nir_src_for_ssa(srcs[s]);
      if (zero_swizzle && zero_swizzle[s])
         memset(alu->src[s].swizzle, 0, sizeof(alu->src[s].swizzle));
      else
         memcpy(alu->src[s].swizzle, orig->src[s].swizzle,
                sizeof(alu->src[s].swizzle));
   }
   nir_def_init(&alu->instr, &alu->def, orig->def.num_components,
                orig->def.bit_size);
   nir_builder_instr_insert(b, &alu->instr);
   return &alu->def;
}

enum src_kind {
   SRC_EXT_SAME,
   SRC_EXT_DIFF,
   SRC_INTERNAL,
   SRC_ACCUM,
};

struct matched_src {
   enum src_kind kind;
   unsigned idx; /* instruction index for SRC_INTERNAL, accum index for SRC_ACCUM */
   nir_def *d1;
   nir_def *d2;
   bool accum_zero_swizzle;
};

static bool
classify_src_pair(nir_def *d1, nir_def *d2, unsigned cur_idx,
                  nir_instr *const *ins1, nir_instr *const *ins2,
                  unsigned num_accums, nir_def *const *init_vals,
                  nir_phi_instr *const *phi8, nir_block *b5,
                  bool allow_accum, struct matched_src *out)
{
   if (d1->num_components != d2->num_components ||
       d1->bit_size != d2->bit_size)
      return false;

   int i1 = find_instr_index(ins1, cur_idx, d1);
   int i2 = find_instr_index(ins2, cur_idx, d2);
   if (i1 >= 0 || i2 >= 0) {
      if (i1 != i2)
         return false;
      out->kind = SRC_INTERNAL;
      out->idx = (unsigned)i1;
      out->d1 = d1;
      out->d2 = d2;
      return true;
   }

   for (unsigned k = 0; k < num_accums; ++k) {
      if (d2 == &phi8[k]->def) {
         if (!allow_accum || d1 != init_vals[k])
            return false;
         out->kind = SRC_ACCUM;
         out->idx = k;
         out->d1 = d1;
         out->d2 = d2;
         return true;
      }
   }

   /* Both operands must be defined outside outer_if so they are valid in
    * both arms of the rewritten if (c1 & c2). */
   if (!def_dominates_block(d1, b5) || !def_dominates_block(d2, b5))
      return false;

   out->kind = (d1 == d2) ? SRC_EXT_SAME : SRC_EXT_DIFF;
   out->idx = 0;
   out->d1 = d1;
   out->d2 = d2;
   return true;
}

static bool
try_pair_outer_if(nir_builder *b, nir_if *outer_if)
{
   nir_def *or_a = NULL, *or_b = NULL;
   if (!match_bool_or(outer_if->condition.ssa, &or_a, &or_b) || or_a == or_b)
      return false;

   nir_block *outer_else = NULL;
   if (!cf_list_is_single_block(&outer_if->else_list, &outer_else) ||
       !block_is_empty(outer_else))
      return false;

   /* Expect exact CF sequence inside outer_if->then_list:
    *   b5 (empty), if1, b8 (phis only), if2, b11 (phis only). */
   nir_cf_node *n0 = exec_node_data(nir_cf_node,
                                    exec_list_get_head(&outer_if->then_list),
                                    node);
   if (!n0 || n0->type != nir_cf_node_block)
      return false;
   nir_block *b5 = nir_cf_node_as_block(n0);
   if (nir_block_is_unreachable(b5) || !block_is_empty(b5))
      return false;

   nir_cf_node *n1 = nir_cf_node_next(n0);
   if (!n1 || n1->type != nir_cf_node_if)
      return false;
   nir_if *if1 = nir_cf_node_as_if(n1);

   nir_cf_node *n2 = nir_cf_node_next(n1);
   if (!n2 || n2->type != nir_cf_node_block)
      return false;
   nir_block *b8 = nir_cf_node_as_block(n2);
   if (!block_has_only_phis(b8))
      return false;

   nir_cf_node *n3 = nir_cf_node_next(n2);
   if (!n3 || n3->type != nir_cf_node_if)
      return false;
   nir_if *if2 = nir_cf_node_as_if(n3);

   nir_cf_node *n4 = nir_cf_node_next(n3);
   if (!n4 || n4->type != nir_cf_node_block || nir_cf_node_next(n4) != NULL)
      return false;
   nir_block *b11 = nir_cf_node_as_block(n4);
   if (!block_has_only_phis(b11))
      return false;

   nir_def *c1 = if1->condition.ssa;
   nir_def *c2 = if2->condition.ssa;
   if (!((c1 == or_a && c2 == or_b) || (c1 == or_b && c2 == or_a)))
      return false;

   nir_block *b6 = NULL, *b7 = NULL, *b9 = NULL, *b10 = NULL;
   if (!cf_list_is_single_block(&if1->then_list, &b6) ||
       !cf_list_is_single_block(&if1->else_list, &b7) || !block_is_empty(b7) ||
       !cf_list_is_single_block(&if2->then_list, &b9) ||
       !cf_list_is_single_block(&if2->else_list, &b10) || !block_is_empty(b10))
      return false;

   /* Collect instructions in b6 and b9. */
   nir_instr *ins1[AGX_PAIR_COND_TEX_MAX_INSTRS];
   nir_instr *ins2[AGX_PAIR_COND_TEX_MAX_INSTRS];
   unsigned n_ins1 = 0, n_ins2 = 0;

   nir_foreach_instr(instr, b6) {
      if (n_ins1 >= AGX_PAIR_COND_TEX_MAX_INSTRS)
         return false;
      ins1[n_ins1++] = instr;
   }
   nir_foreach_instr(instr, b9) {
      if (n_ins2 >= AGX_PAIR_COND_TEX_MAX_INSTRS)
         return false;
      ins2[n_ins2++] = instr;
   }
   if (n_ins1 == 0 || n_ins1 != n_ins2)
      return false;

   /* Collect phis in b8 and pair them with b11 phis via b10 incoming values. */
   nir_phi_instr *phi8[AGX_PAIR_COND_TEX_MAX_ACCUMS];
   nir_phi_instr *phi11_for_k[AGX_PAIR_COND_TEX_MAX_ACCUMS];
   nir_def *init_vals[AGX_PAIR_COND_TEX_MAX_ACCUMS];
   unsigned accum_out_idx[AGX_PAIR_COND_TEX_MAX_ACCUMS];
   unsigned num_accums = 0;

   nir_foreach_phi(phi, b8) {
      if (num_accums >= AGX_PAIR_COND_TEX_MAX_ACCUMS)
         return false;
      nir_def *v_then = phi_src_for_block(phi, b6);
      nir_def *v_else = phi_src_for_block(phi, b7);
      if (!v_then || !v_else || !def_dominates_block(v_else, b5))
         return false;

      int idx1 = find_instr_index(ins1, n_ins1, v_then);
      if (idx1 < 0)
         return false;

      /* Every use of phi8 must stay inside b9 or b11. */
      nir_foreach_use_including_if(use, &phi->def) {
         if (nir_src_is_if(use))
            return false;
         nir_block *ub = nir_src_use_instr(use)->block;
         if (ub != b9 && ub != b11)
            return false;
      }

      phi8[num_accums] = phi;
      phi11_for_k[num_accums] = NULL;
      init_vals[num_accums] = v_else;
      accum_out_idx[num_accums] = (unsigned)idx1;
      num_accums++;
   }

   if (num_accums == 0)
      return false;

   unsigned num_phi11 = 0;
   nir_foreach_phi(phi, b11) {
      nir_def *v_then = phi_src_for_block(phi, b9);
      nir_def *v_else = phi_src_for_block(phi, b10);
      if (!v_then || !v_else)
         return false;

      int k = -1;
      for (unsigned i = 0; i < num_accums; ++i) {
         if (&phi8[i]->def == v_else) {
            k = (int)i;
            break;
         }
      }
      if (k < 0 || phi11_for_k[k] != NULL)
         return false;

      int idx2 = find_instr_index(ins2, n_ins2, v_then);
      if (idx2 < 0 || (unsigned)idx2 != accum_out_idx[k])
         return false;

      phi11_for_k[k] = phi;
      num_phi11++;
   }

   if (num_phi11 != num_accums)
      return false;

   /* Verify every def in b6/b9 only feeds its own block or its merge phis. */
   for (unsigned i = 0; i < n_ins1; ++i) {
      nir_def *d1 = nir_instr_def(ins1[i]);
      nir_def *d2 = nir_instr_def(ins2[i]);
      if (!d1 || !d2)
         return false;
      nir_foreach_use_including_if(use, d1) {
         if (nir_src_is_if(use))
            return false;
         nir_block *ub = nir_src_use_instr(use)->block;
         if (ub != b6 && ub != b8)
            return false;
      }
      nir_foreach_use_including_if(use, d2) {
         if (nir_src_is_if(use))
            return false;
         nir_block *ub = nir_src_use_instr(use)->block;
         if (ub != b9 && ub != b11)
            return false;
      }
   }

   /* Match instructions 1-to-1 and find the unique compatible texture pair. */
   int tex_pos = -1;
   struct matched_src alu_srcs[AGX_PAIR_COND_TEX_MAX_INSTRS][NIR_MAX_VEC_COMPONENTS];
   struct matched_src tex_srcs[16];
   unsigned num_tex_srcs = 0;

   for (unsigned i = 0; i < n_ins1; ++i) {
      if (ins1[i]->type != ins2[i]->type)
         return false;

      switch (ins1[i]->type) {
      case nir_instr_type_tex: {
         if (tex_pos >= 0)
            return false;
         nir_tex_instr *t1 = nir_instr_as_tex(ins1[i]);
         nir_tex_instr *t2 = nir_instr_as_tex(ins2[i]);
         if (t1->num_srcs > ARRAY_SIZE(tex_srcs) ||
             !tex_instrs_compatible(t1, t2, b5))
            return false;
         for (unsigned s = 0; s < t1->num_srcs; ++s) {
            if (!classify_src_pair(t1->src[s].src.ssa, t2->src[s].src.ssa, i,
                                   ins1, ins2, num_accums, init_vals, phi8, b5,
                                   false /* tex2 cannot depend on b6/b8 */,
                                   &tex_srcs[s]))
               return false;
         }
         num_tex_srcs = t1->num_srcs;
         tex_pos = (int)i;
         break;
      }
      case nir_instr_type_alu: {
         nir_alu_instr *a1 = nir_instr_as_alu(ins1[i]);
         nir_alu_instr *a2 = nir_instr_as_alu(ins2[i]);
         unsigned num_inputs = nir_op_infos[a1->op].num_inputs;
         if (a1->op != a2->op ||
             a1->def.num_components != a2->def.num_components ||
             a1->def.bit_size != a2->def.bit_size ||
             a1->fp_math_ctrl != a2->fp_math_ctrl ||
             a1->no_signed_wrap != a2->no_signed_wrap ||
             a1->no_unsigned_wrap != a2->no_unsigned_wrap ||
             num_inputs > NIR_MAX_VEC_COMPONENTS)
            return false;

         bool allow_accum = (tex_pos >= 0);
         for (unsigned s = 0; s < num_inputs; ++s) {
            unsigned comps = nir_ssa_alu_instr_src_components(a1, s);
            nir_def *d1 = a1->src[s].src.ssa;
            nir_def *d2 = a2->src[s].src.ssa;
            bool matched_scalar_accum = false;

            /* Arm 1 may read a swizzled component of a vector (e.g. %22.y)
             * while b8's merge phi carries a scalar mov of that component
             * (%36 = mov %22.y) and arm 2 reads the scalar phi directly. */
            if (allow_accum && comps == 1 && d2->num_components == 1 &&
                a2->src[s].swizzle[0] == 0) {
               for (unsigned k = 0; k < num_accums; ++k) {
                  if (d2 == &phi8[k]->def && init_vals[k]->num_components == 1 &&
                      d1->bit_size == d2->bit_size) {
                     nir_scalar s1_res =
                        nir_scalar_resolved(d1, a1->src[s].swizzle[0]);
                     nir_scalar init_res =
                        nir_scalar_resolved(init_vals[k], 0);
                     if (nir_scalar_equal(s1_res, init_res)) {
                        alu_srcs[i][s] = (struct matched_src){
                           .kind = SRC_ACCUM,
                           .idx = k,
                           .d1 = init_vals[k],
                           .d2 = d2,
                           .accum_zero_swizzle = true,
                        };
                        matched_scalar_accum = true;
                        break;
                     }
                  }
               }
            }
            if (matched_scalar_accum)
               continue;

            for (unsigned c = 0; c < comps; ++c) {
               if (a1->src[s].swizzle[c] != a2->src[s].swizzle[c])
                  return false;
            }
            alu_srcs[i][s].accum_zero_swizzle = false;
            if (!classify_src_pair(d1, d2, i, ins1, ins2, num_accums,
                                   init_vals, phi8, b5, allow_accum,
                                   &alu_srcs[i][s]))
               return false;
         }
         break;
      }
      case nir_instr_type_load_const: {
         nir_load_const_instr *c1_lc = nir_instr_as_load_const(ins1[i]);
         nir_load_const_instr *c2_lc = nir_instr_as_load_const(ins2[i]);
         if (c1_lc->def.num_components != c2_lc->def.num_components ||
             c1_lc->def.bit_size != c2_lc->def.bit_size ||
             memcmp(c1_lc->value, c2_lc->value,
                    c1_lc->def.num_components * sizeof(nir_const_value)) != 0)
            return false;
         break;
      }
      default:
         return false;
      }
   }

   if (tex_pos < 0)
      return false;

   /* Rewrite inside outer_if->then_list right before if1:
    *   both = iand(c1, c2)
    *   if (both) {
    *      pre-tex ALU 1, pre-tex ALU 2
    *      tex1, tex2   (back-to-back!)
    *      post-tex ALU 1, post-tex ALU 2
    *   } else {
    *      merged pre-tex ALU
    *      merged tex (with bcsel on differing srcs)
    *      merged post-tex ALU (with bcsel on differing external srcs)
    *   }
    *   merge_phis = phi(then: acc2, else: accm)
    */
   b->cursor = nir_after_block(b5);
   nir_def *both = nir_iand(b, c1, c2);
   nir_if *new_if = nir_push_if(b, both);

   /* --- THEN arm (both c1 and c2 are true) --- */
   nir_def *then1_defs[AGX_PAIR_COND_TEX_MAX_INSTRS];
   nir_def *then2_defs[AGX_PAIR_COND_TEX_MAX_INSTRS];

   /* 1. Pre-tex instructions for arm 1, then arm 2. */
   for (unsigned i = 0; i < (unsigned)tex_pos; ++i) {
      if (ins1[i]->type == nir_instr_type_load_const) {
         nir_load_const_instr *lc = nir_instr_as_load_const(ins1[i]);
         nir_load_const_instr *n =
            nir_load_const_instr_create(b->shader, lc->def.num_components,
                                        lc->def.bit_size);
         memcpy(n->value, lc->value,
                lc->def.num_components * sizeof(nir_const_value));
         nir_builder_instr_insert(b, &n->instr);
         then1_defs[i] = &n->def;
         then2_defs[i] = &n->def;
      } else {
         nir_alu_instr *a1 = nir_instr_as_alu(ins1[i]);
         unsigned num_inputs = nir_op_infos[a1->op].num_inputs;
         nir_def *s1[NIR_MAX_VEC_COMPONENTS];
         nir_def *s2[NIR_MAX_VEC_COMPONENTS];
         for (unsigned s = 0; s < num_inputs; ++s) {
            struct matched_src *ms = &alu_srcs[i][s];
            s1[s] = (ms->kind == SRC_INTERNAL) ? then1_defs[ms->idx] : ms->d1;
            s2[s] = (ms->kind == SRC_INTERNAL) ? then2_defs[ms->idx] : ms->d2;
         }
         then1_defs[i] = clone_alu_with_srcs(b, a1, s1, NULL);
         then2_defs[i] =
            clone_alu_with_srcs(b, nir_instr_as_alu(ins2[i]), s2, NULL);
      }
   }

   /* 2. Emit tex1 and tex2 BACK-TO-BACK before consuming either result! */
   {
      nir_tex_instr *t1 = nir_instr_as_tex(ins1[tex_pos]);
      nir_tex_instr *t2 = nir_instr_as_tex(ins2[tex_pos]);
      nir_def *s1[16], *s2[16];
      for (unsigned s = 0; s < num_tex_srcs; ++s) {
         struct matched_src *ms = &tex_srcs[s];
         s1[s] = (ms->kind == SRC_INTERNAL) ? then1_defs[ms->idx] : ms->d1;
         s2[s] = (ms->kind == SRC_INTERNAL) ? then2_defs[ms->idx] : ms->d2;
      }
      then1_defs[tex_pos] = &clone_tex_with_srcs(b, t1, s1)->def;
      then2_defs[tex_pos] = &clone_tex_with_srcs(b, t2, s2)->def;
   }

   /* 3. Post-tex ALU for arm 1, then arm 2 (chained on arm 1's accum outputs). */
   for (unsigned i = (unsigned)tex_pos + 1; i < n_ins1; ++i) {
      if (ins1[i]->type == nir_instr_type_load_const) {
         nir_load_const_instr *lc = nir_instr_as_load_const(ins1[i]);
         nir_load_const_instr *n =
            nir_load_const_instr_create(b->shader, lc->def.num_components,
                                        lc->def.bit_size);
         memcpy(n->value, lc->value,
                lc->def.num_components * sizeof(nir_const_value));
         nir_builder_instr_insert(b, &n->instr);
         then1_defs[i] = &n->def;
      } else {
         nir_alu_instr *a1 = nir_instr_as_alu(ins1[i]);
         unsigned num_inputs = nir_op_infos[a1->op].num_inputs;
         nir_def *s1[NIR_MAX_VEC_COMPONENTS];
         bool zswz[NIR_MAX_VEC_COMPONENTS] = {false};
         for (unsigned s = 0; s < num_inputs; ++s) {
            struct matched_src *ms = &alu_srcs[i][s];
            switch (ms->kind) {
            case SRC_INTERNAL:
               s1[s] = then1_defs[ms->idx];
               break;
            case SRC_ACCUM:
               s1[s] = init_vals[ms->idx];
               zswz[s] = ms->accum_zero_swizzle;
               break;
            default:
               s1[s] = ms->d1;
               break;
            }
         }
         then1_defs[i] = clone_alu_with_srcs(b, a1, s1, zswz);
      }
   }

   for (unsigned i = (unsigned)tex_pos + 1; i < n_ins2; ++i) {
      if (ins2[i]->type == nir_instr_type_load_const) {
         then2_defs[i] = then1_defs[i];
      } else {
         nir_alu_instr *a2 = nir_instr_as_alu(ins2[i]);
         unsigned num_inputs = nir_op_infos[a2->op].num_inputs;
         nir_def *s2[NIR_MAX_VEC_COMPONENTS];
         for (unsigned s = 0; s < num_inputs; ++s) {
            struct matched_src *ms = &alu_srcs[i][s];
            switch (ms->kind) {
            case SRC_INTERNAL:
               s2[s] = then2_defs[ms->idx];
               break;
            case SRC_ACCUM:
               s2[s] = then1_defs[accum_out_idx[ms->idx]];
               break;
            default:
               s2[s] = ms->d2;
               break;
            }
         }
         then2_defs[i] = clone_alu_with_srcs(b, a2, s2, NULL);
      }
   }

   nir_block *new_then_blk = nir_cursor_current_block(b->cursor);

   /* --- ELSE arm (exactly one of c1, c2 is true) --- */
   nir_push_else(b, new_if);
   nir_def *else_defs[AGX_PAIR_COND_TEX_MAX_INSTRS];
   struct {
      nir_def *d1;
      nir_def *d2;
      nir_def *sel;
   } sel_cache[16];
   unsigned sel_cache_cnt = 0;

   for (unsigned i = 0; i < n_ins1; ++i) {
      if (ins1[i]->type == nir_instr_type_load_const) {
         nir_load_const_instr *lc = nir_instr_as_load_const(ins1[i]);
         nir_load_const_instr *n =
            nir_load_const_instr_create(b->shader, lc->def.num_components,
                                        lc->def.bit_size);
         memcpy(n->value, lc->value,
                lc->def.num_components * sizeof(nir_const_value));
         nir_builder_instr_insert(b, &n->instr);
         else_defs[i] = &n->def;
      } else if (ins1[i]->type == nir_instr_type_tex) {
         nir_tex_instr *t1 = nir_instr_as_tex(ins1[i]);
         nir_def *sm[16];
         for (unsigned s = 0; s < num_tex_srcs; ++s) {
            struct matched_src *ms = &tex_srcs[s];
            switch (ms->kind) {
            case SRC_INTERNAL:
               sm[s] = else_defs[ms->idx];
               break;
            case SRC_EXT_SAME:
               sm[s] = ms->d1;
               break;
            case SRC_EXT_DIFF: {
               nir_def *sel = NULL;
               for (unsigned c = 0; c < sel_cache_cnt; ++c) {
                  if (sel_cache[c].d1 == ms->d1 && sel_cache[c].d2 == ms->d2) {
                     sel = sel_cache[c].sel;
                     break;
                  }
               }
               if (!sel) {
                  sel = build_scalar_clean_bcsel(b, c1, ms->d1, ms->d2);
                  if (sel_cache_cnt < ARRAY_SIZE(sel_cache)) {
                     sel_cache[sel_cache_cnt].d1 = ms->d1;
                     sel_cache[sel_cache_cnt].d2 = ms->d2;
                     sel_cache[sel_cache_cnt].sel = sel;
                     sel_cache_cnt++;
                  }
               }
               sm[s] = sel;
               break;
            }
            default:
               UNREACHABLE("tex src cannot be accum");
            }
         }
         else_defs[i] = &clone_tex_with_srcs(b, t1, sm)->def;
      } else {
         nir_alu_instr *a1 = nir_instr_as_alu(ins1[i]);
         unsigned num_inputs = nir_op_infos[a1->op].num_inputs;
         nir_def *sm[NIR_MAX_VEC_COMPONENTS];
         bool zswz[NIR_MAX_VEC_COMPONENTS] = {false};
         for (unsigned s = 0; s < num_inputs; ++s) {
            struct matched_src *ms = &alu_srcs[i][s];
            switch (ms->kind) {
            case SRC_INTERNAL:
               sm[s] = else_defs[ms->idx];
               break;
            case SRC_ACCUM:
               sm[s] = init_vals[ms->idx];
               zswz[s] = ms->accum_zero_swizzle;
               break;
            case SRC_EXT_SAME:
               sm[s] = ms->d1;
               break;
            case SRC_EXT_DIFF: {
               nir_def *sel = NULL;
               for (unsigned c = 0; c < sel_cache_cnt; ++c) {
                  if (sel_cache[c].d1 == ms->d1 && sel_cache[c].d2 == ms->d2) {
                     sel = sel_cache[c].sel;
                     break;
                  }
               }
               if (!sel) {
                  sel = build_scalar_clean_bcsel(b, c1, ms->d1, ms->d2);
                  if (sel_cache_cnt < ARRAY_SIZE(sel_cache)) {
                     sel_cache[sel_cache_cnt].d1 = ms->d1;
                     sel_cache[sel_cache_cnt].d2 = ms->d2;
                     sel_cache[sel_cache_cnt].sel = sel;
                     sel_cache_cnt++;
                  }
               }
               sm[s] = sel;
               break;
            }
            }
         }
         else_defs[i] = clone_alu_with_srcs(b, a1, sm, zswz);
      }
   }

   nir_block *new_else_blk = nir_cursor_current_block(b->cursor);
   nir_pop_if(b, new_if);

   /* Insert merge phis right after new_if and redirect b11 phis' uses. */
   for (unsigned k = 0; k < num_accums; ++k) {
      nir_def *v_then = then2_defs[accum_out_idx[k]];
      nir_def *v_else = else_defs[accum_out_idx[k]];
      nir_phi_instr *mphi = nir_phi_instr_create(b->shader);
      nir_def_init(&mphi->instr, &mphi->def, v_then->num_components,
                   v_then->bit_size);
      nir_phi_instr_add_src(mphi, new_then_blk, v_then);
      nir_phi_instr_add_src(mphi, new_else_blk, v_else);
      nir_builder_instr_insert(b, &mphi->instr);

      nir_def_rewrite_uses(&phi11_for_k[k]->def, &mphi->def);
      nir_instr_remove(&phi11_for_k[k]->instr);
   }

   /* Remove the dead if2, b8 phis, and if1; NIR stitches the merge block onto
    * b11's outgoing edge and updates outer merge phi predecessors cleanly. */
   nir_cf_node_remove(&if2->cf_node);
   for (unsigned k = 0; k < num_accums; ++k)
      nir_instr_remove(&phi8[k]->instr);
   nir_cf_node_remove(&if1->cf_node);

   return true;
}

static bool
pair_cf_list(nir_builder *b, struct exec_list *list, unsigned *rewrites)
{
   bool progress = false;

   foreach_list_typed_safe(nir_cf_node, node, node, list) {
      if (*rewrites >= AGX_PAIR_COND_TEX_MAX_REWRITES)
         break;

      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (try_pair_outer_if(b, nif)) {
            (*rewrites)++;
            progress = true;
            nir_progress(true, b->impl, nir_metadata_none);
            nir_metadata_require(b->impl, nir_metadata_dominance);
         } else {
            progress |= pair_cf_list(b, &nif->then_list, rewrites);
            progress |= pair_cf_list(b, &nif->else_list, rewrites);
         }
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= pair_cf_list(b, &loop->body, rewrites);
         progress |= pair_cf_list(b, &loop->continue_list, rewrites);
      }
   }

   return progress;
}

bool
agx_nir_opt_pair_cond_tex(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_dominance);

      nir_builder b = nir_builder_create(impl);
      unsigned rewrites = 0;
      bool impl_progress = pair_cf_list(&b, &impl->body, &rewrites);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}
