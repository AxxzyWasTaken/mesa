/*
 * Copyright © 2021 Valve Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include <limits.h>
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/set.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_instr_set.h"

/* This pass provides a way to move computations that are always the same for
 * an entire draw/compute dispatch into a "preamble" that runs before the main
 * entrypoint.
 *
 * We also expose a separate API to get or construct the preamble of a shader
 * in case backends want to insert their own code.
 */

nir_function_impl *
nir_shader_get_preamble(nir_shader *shader)
{
   nir_function_impl *entrypoint = nir_shader_get_entrypoint(shader);
   if (entrypoint->preamble) {
      return entrypoint->preamble->impl;
   } else {
      nir_function *preamble = nir_function_create(shader, "@preamble");
      preamble->is_preamble = true;
      nir_function_impl *impl = nir_function_impl_create(preamble);
      entrypoint->preamble = preamble;
      return impl;
   }
}

typedef struct def_state {
   bool can_move;
   bool candidate;
   bool must_stay;
   bool may_replace;

   unsigned can_move_users;

   unsigned size, align;
   nir_preamble_class class;
   nir_preamble_class orig_class;

   nir_intrinsic_instr *store;
   nir_instr *cloned_instr;
   unsigned offset;

   /* Average the cost of a value among its users, to try to account for
    * values that have multiple can_move uses.
    */
   float value;

   /* Overall benefit, i.e. the value minus any cost to inserting
    * load_preamble.
    */
   float benefit;

   /* With share_equal_values: the candidate whose storage this candidate
    * shares because it computes the same value, or NULL.
    */
   struct def_state *leader;

   /* The candidate was cloned into the preamble outside any reconstructed
    * if, so a store after its clone precedes every later point of the
    * preamble.
    */
   bool cloned_unconditionally;

   /* Whether storage was assigned, so the main shader will load the value
    * instead of computing it.
    */
   bool replaced;

   /* Whether a movable definition is left in the main shader, given which
    * definitions are replaced.
    */
   bool stays;

   /* The components that are stored, and the size of storing all of them. */
   nir_component_mask_t components;
   unsigned full_size;

   /* With trim_unused_components: another definition that uses the same
    * storage, or NULL. The definitions of one slot form a tree.
    */
   struct def_state *slot;
} def_state;

typedef struct {
   /* Per-definition array of states */
   def_state *states;

   /* Number of levels of non-uniform control flow we're in. We don't
    * reconstruct loops, so loops count as non-uniform conservatively. If-else
    * is counted if the condition is not marked can_move.
    */
   unsigned nonuniform_cf_nesting;

   /* Set of nir_if's that must be reconstructed in the preamble. Note an if may
    * need reconstruction even when not entirely moved. This does not account
    * for nesting: the parent CF nodes of ifs in this set must be reconstructed
    * but may not be in this set, even if the parent is another if.
    */
   struct set *reconstructed_ifs;

   /* Set of definitions that must be reconstructed in the preamble. This is a
    * subset of can_move instructions, determined after replacement.
    */
   BITSET_WORD *reconstructed_defs;

   nir_def *def;

   /* With share_equal_values: per-definition index of the first movable
    * definition in program order that computes the same value (itself if
    * none), and the definitions by index.
    */
   unsigned *value_rep;
   nir_def **defs;

   /* Depth of reconstructed ifs at the preamble builder's cursor. */
   unsigned preamble_if_depth;

   const nir_opt_preamble_options *options;
} opt_preamble_ctx;

static bool
instr_can_speculate(nir_instr *instr)
{
   if (instr->type == nir_instr_type_phi)
      return true;

   return nir_instr_can_speculate(instr);
}

static float
get_instr_cost(nir_instr *instr, const nir_opt_preamble_options *options)
{
   /* No backend will want to hoist load_const or undef by itself, so handle
    * this for them.
    */
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return 0;

   return options->instr_cost_cb(instr, options->cb_data);
}

static bool
can_move_src(nir_src *src, void *state)
{
   opt_preamble_ctx *ctx = state;

   return ctx->states[src->ssa->index].can_move;
}

static bool
can_move_srcs(nir_instr *instr, opt_preamble_ctx *ctx)
{
   return nir_foreach_src(instr, can_move_src, ctx);
}

static bool
can_move_intrinsic(nir_intrinsic_instr *instr, opt_preamble_ctx *ctx)
{
   switch (instr->intrinsic) {
   /* Intrinsics which can always be moved */
   case nir_intrinsic_load_work_dim:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_ray_launch_size:
   case nir_intrinsic_load_is_indexed_draw:
   case nir_intrinsic_load_viewport_scale:
   case nir_intrinsic_load_user_clip_plane:
   case nir_intrinsic_load_viewport_x_scale:
   case nir_intrinsic_load_viewport_y_scale:
   case nir_intrinsic_load_viewport_z_scale:
   case nir_intrinsic_load_viewport_offset:
   case nir_intrinsic_load_viewport_x_offset:
   case nir_intrinsic_load_viewport_y_offset:
   case nir_intrinsic_load_viewport_z_offset:
   case nir_intrinsic_load_blend_const_color_a_float:
   case nir_intrinsic_load_blend_const_color_b_float:
   case nir_intrinsic_load_blend_const_color_g_float:
   case nir_intrinsic_load_blend_const_color_r_float:
   case nir_intrinsic_load_blend_const_color_rgba:
   case nir_intrinsic_load_blend_const_color_aaaa8888_unorm:
   case nir_intrinsic_load_blend_const_color_rgba8888_unorm:
   case nir_intrinsic_load_line_width:
   case nir_intrinsic_load_aa_line_width:
   case nir_intrinsic_load_fb_layers_v3d:
   case nir_intrinsic_load_fep_w_v3d:
   case nir_intrinsic_load_tcs_num_patches_amd:
   case nir_intrinsic_load_sample_positions_pan:
   case nir_intrinsic_load_pipeline_stat_query_enabled_amd:
   case nir_intrinsic_load_prim_gen_query_enabled_amd:
   case nir_intrinsic_load_prim_xfb_query_enabled_amd:
   case nir_intrinsic_load_clamp_vertex_color_amd:
   case nir_intrinsic_load_cull_face_negative_determinant_enabled_amd:
   case nir_intrinsic_load_cull_face_positive_determinant_enabled_amd:
   case nir_intrinsic_load_cull_small_triangles_enabled_amd:
   case nir_intrinsic_load_cull_small_lines_enabled_amd:
   case nir_intrinsic_load_cull_any_enabled_amd:
   case nir_intrinsic_load_cull_small_triangle_precision_amd:
   case nir_intrinsic_load_vbo_base_agx:
      return true;

   /* Intrinsics which can be moved depending on hardware */
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_draw_id:
   case nir_intrinsic_load_draw_id_offset_ir3:
      return ctx->options->drawid_uniform;

   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_load_num_subgroups:
      return ctx->options->subgroup_size_uniform;

   case nir_intrinsic_load_workgroup_size:
      return ctx->options->load_workgroup_size_allowed;

   /* Intrinsics which can be moved if the sources can */
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_push_data_intel:
   case nir_intrinsic_get_ubo_size:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_ballot_bitfield_extract:
   case nir_intrinsic_ballot_find_lsb:
   case nir_intrinsic_ballot_find_msb:
   case nir_intrinsic_ballot_bit_count_reduce:
   case nir_intrinsic_load_deref:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_uniform:
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_constant:
   case nir_intrinsic_load_sample_pos_from_id:
   case nir_intrinsic_load_kernel_input:
   case nir_intrinsic_load_buffer_amd:
   case nir_intrinsic_image_levels:
   case nir_intrinsic_image_deref_levels:
   case nir_intrinsic_bindless_image_levels:
   case nir_intrinsic_image_heap_levels:
   case nir_intrinsic_image_samples:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_bindless_image_samples:
   case nir_intrinsic_image_heap_samples:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_image_heap_size:
   case nir_intrinsic_vulkan_resource_index:
   case nir_intrinsic_vulkan_resource_reindex:
   case nir_intrinsic_load_vulkan_descriptor:
   case nir_intrinsic_quad_swizzle_amd:
   case nir_intrinsic_masked_swizzle_amd:
   case nir_intrinsic_load_ssbo_address:
   case nir_intrinsic_bindless_resource_ir3:
   case nir_intrinsic_load_const_ir3:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
      return can_move_srcs(&instr->instr, ctx);

   /* Image/SSBO loads can be moved if they are CAN_REORDER and their
    * sources can be moved.
    */
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_samples_identical:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_image_heap_load:
      if (ctx->options->no_textures)
         return false;
      FALLTHROUGH;
   case nir_intrinsic_load_global_bounded:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ssbo_intel:
   case nir_intrinsic_load_ssbo_ir3:
   case nir_intrinsic_load_global_offset:
   case nir_intrinsic_load_agx:
      return (nir_intrinsic_access(instr) & ACCESS_CAN_REORDER) &&
             can_move_srcs(&instr->instr, ctx);

   default:
      return false;
   }
}

static bool
can_move_instr(nir_instr *instr, opt_preamble_ctx *ctx)
{
   /* If we are only contained within uniform control flow, no speculation is
    * needed since the control flow will be reconstructed in the preamble. But
    * if we are not, we must be able to speculate instructions to move them.
    */
   if (ctx->nonuniform_cf_nesting > 0 && !instr_can_speculate(instr))
      return false;

   switch (instr->type) {
   case nir_instr_type_tex: {
      if (ctx->options->no_textures)
         return false;
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      /* See note below about derivatives. We have special code to convert tex
       * to txd, though, because it's a common case.
       */
      if (nir_tex_instr_has_implicit_derivative(tex) &&
          tex->op != nir_texop_tex) {
         return false;
      }
      return can_move_srcs(instr, ctx);
   }
   case nir_instr_type_alu:
      return can_move_srcs(instr, ctx);

   case nir_instr_type_intrinsic:
      return can_move_intrinsic(nir_instr_as_intrinsic(instr), ctx);

   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;

   case nir_instr_type_deref: {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      if (deref->deref_type == nir_deref_type_var) {
         switch (deref->modes) {
         case nir_var_uniform:
         case nir_var_mem_ubo:
            return true;
         default:
            return false;
         }
      } else {
         return can_move_srcs(instr, ctx);
      }
   }

   /* We can only move phis if all of their sources are movable, and it is a phi
    * for an if-else that is itself movable.
    */
   case nir_instr_type_phi: {
      nir_cf_node *prev_node = nir_cf_node_prev(&instr->block->cf_node);
      if (!prev_node)
         return false;

      if (prev_node->type != nir_cf_node_if) {
         assert(prev_node->type == nir_cf_node_loop);
         return false;
      }

      nir_if *nif = nir_cf_node_as_if(prev_node);
      if (!can_move_src(&nif->condition, ctx))
         return false;

      return can_move_srcs(instr, ctx);
   }

   default:
      return false;
   }
}

/* True if we should avoid making this a candidate. This is only called on
 * instructions we already determined we can move, this just makes it so that
 * uses of this instruction cannot be rewritten. Typically this happens
 * because of static constraints on the IR, for example some deref chains
 * cannot be broken.
 */
static bool
avoid_instr(nir_instr *instr, const nir_opt_preamble_options *options)
{
   if (instr->type == nir_instr_type_deref)
      return true;

   return options->avoid_instr_cb(instr, options->cb_data);
}

static bool
update_src_value(nir_src *src, void *data)
{
   opt_preamble_ctx *ctx = data;

   def_state *state = &ctx->states[ctx->def->index];
   def_state *src_state = &ctx->states[src->ssa->index];

   assert(src_state->can_move);

   /* If an instruction has can_move and non-can_move users, it becomes a
    * candidate and its value shouldn't propagate downwards. For example,
    * imagine a chain like this:
    *
    *         -- F (cannot move)
    *        /
    *  A <-- B <-- C <-- D <-- E (cannot move)
    *
    * B and D are marked candidates. Picking B removes A and B, picking D
    * removes C and D, and picking both removes all 4. Therefore B and D are
    * independent and B's value shouldn't flow into D.
    *
    * A similar argument holds for must_stay values.
    */
   if (!src_state->must_stay && !src_state->candidate)
      state->value += src_state->value;
   return true;
}

static int
candidate_sort(const void *data1, const void *data2)
{
   const def_state *state1 = *(def_state **)data1;
   const def_state *state2 = *(def_state **)data2;

   float value1 = state1->value / state1->size;
   float value2 = state2->value / state2->size;
   if (value1 < value2)
      return 1;
   else if (value1 > value2)
      return -1;
   else
      return 0;
}

/*
 * Value numbering of movable definitions for share_equal_values.
 *
 * Every movable definition computes a value that is the same for the whole
 * draw, and that value depends only on the operation and the values of its
 * sources. Two movable definitions with the same operation and equal source
 * values therefore compute the same value regardless of where they sit, even
 * when neither dominates the other so CSE cannot merge them. Number them in
 * program order (sources before uses; phis are never shared) so that each
 * definition maps to the first equal one.
 */
static bool
value_shareable(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      return info->has_dest && (info->flags & NIR_INTRINSIC_CAN_ELIMINATE) &&
             nir_intrinsic_can_reorder(intr);
   }
   default:
      return false;
   }
}

static uint32_t
hash_u32(uint32_t hash, uint32_t v)
{
   /* FNV-1a over the four bytes */
   for (unsigned i = 0; i < 4; ++i) {
      hash ^= (v >> (8 * i)) & 0xff;
      hash *= 16777619u;
   }
   return hash;
}

static uint32_t
hash_shared_value(const opt_preamble_ctx *ctx, nir_instr *instr)
{
   uint32_t h = hash_u32(2166136261u, instr->type);
   nir_def *def = nir_instr_def(instr);
   h = hash_u32(h, def->bit_size | (def->num_components << 8));

   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      h = hash_u32(h, alu->op);
      h = hash_u32(h, alu->fp_math_ctrl | (alu->no_signed_wrap << 30) |
                         ((uint32_t)alu->no_unsigned_wrap << 31));
      for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
         h = hash_u32(h, ctx->value_rep[alu->src[s].src.ssa->index]);
         for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, s); ++c)
            h = hash_u32(h, alu->src[s].swizzle[c]);
      }
      return h;
   }
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      for (unsigned c = 0; c < lc->def.num_components; ++c) {
         uint64_t v = nir_const_value_as_uint(lc->value[c], lc->def.bit_size);
         h = hash_u32(h, (uint32_t)v);
         h = hash_u32(h, (uint32_t)(v >> 32));
      }
      return h;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      h = hash_u32(h, intr->intrinsic);
      for (unsigned i = 0; i < info->num_indices; ++i)
         h = hash_u32(h, intr->const_index[i]);
      for (unsigned s = 0; s < info->num_srcs; ++s)
         h = hash_u32(h, ctx->value_rep[intr->src[s].ssa->index]);
      return h;
   }
   default:
      UNREACHABLE("not shareable");
   }
}

static bool
shared_values_equal(const opt_preamble_ctx *ctx, nir_instr *a, nir_instr *b)
{
   if (a->type != b->type)
      return false;

   nir_def *da = nir_instr_def(a), *db = nir_instr_def(b);
   if (da->bit_size != db->bit_size || da->num_components != db->num_components)
      return false;

   switch (a->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *x = nir_instr_as_alu(a), *y = nir_instr_as_alu(b);
      if (x->op != y->op || x->fp_math_ctrl != y->fp_math_ctrl ||
          x->no_signed_wrap != y->no_signed_wrap ||
          x->no_unsigned_wrap != y->no_unsigned_wrap)
         return false;
      for (unsigned s = 0; s < nir_op_infos[x->op].num_inputs; ++s) {
         if (x->src[s].src.ssa->bit_size != y->src[s].src.ssa->bit_size ||
             ctx->value_rep[x->src[s].src.ssa->index] !=
                ctx->value_rep[y->src[s].src.ssa->index])
            return false;
         for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(x, s); ++c) {
            if (x->src[s].swizzle[c] != y->src[s].swizzle[c])
               return false;
         }
      }
      return true;
   }
   case nir_instr_type_load_const: {
      nir_load_const_instr *x = nir_instr_as_load_const(a);
      nir_load_const_instr *y = nir_instr_as_load_const(b);
      for (unsigned c = 0; c < x->def.num_components; ++c) {
         if (nir_const_value_as_uint(x->value[c], x->def.bit_size) !=
             nir_const_value_as_uint(y->value[c], y->def.bit_size))
            return false;
      }
      return true;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *x = nir_instr_as_intrinsic(a);
      nir_intrinsic_instr *y = nir_instr_as_intrinsic(b);
      const nir_intrinsic_info *info = &nir_intrinsic_infos[x->intrinsic];
      if (x->intrinsic != y->intrinsic || x->num_components != y->num_components)
         return false;
      for (unsigned i = 0; i < info->num_indices; ++i) {
         if (x->const_index[i] != y->const_index[i])
            return false;
      }
      for (unsigned s = 0; s < info->num_srcs; ++s) {
         if (nir_src_num_components(x->src[s]) != nir_src_num_components(y->src[s]) ||
             x->src[s].ssa->bit_size != y->src[s].ssa->bit_size ||
             ctx->value_rep[x->src[s].ssa->index] !=
                ctx->value_rep[y->src[s].ssa->index])
            return false;
      }
      return true;
   }
   default:
      return false;
   }
}

static void
number_shared_values(opt_preamble_ctx *ctx, nir_function_impl *impl)
{
   const unsigned n = impl->ssa_alloc;
   ctx->value_rep = malloc(n * sizeof(*ctx->value_rep));
   ctx->defs = calloc(n, sizeof(*ctx->defs));
   unsigned *next_in_bucket = malloc(n * sizeof(*next_in_bucket));
   struct hash_table_u64 *buckets = _mesa_hash_table_u64_create(NULL);

   for (unsigned i = 0; i < n; ++i)
      ctx->value_rep[i] = i;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !ctx->states[def->index].can_move)
            continue;

         ctx->defs[def->index] = def;
         if (!value_shareable(instr))
            continue;

         const uint32_t h = hash_shared_value(ctx, instr);
         const uintptr_t head =
            (uintptr_t)_mesa_hash_table_u64_search(buckets, h);
         unsigned found = UINT_MAX;

         for (uintptr_t i = head; i != 0; i = next_in_bucket[i - 1]) {
            if (shared_values_equal(ctx, instr, nir_def_instr(ctx->defs[i - 1]))) {
               found = i - 1;
               break;
            }
         }

         if (found != UINT_MAX) {
            ctx->value_rep[def->index] = found;
         } else {
            next_in_bucket[def->index] = head;
            _mesa_hash_table_u64_insert(buckets, h,
                                        (void *)(uintptr_t)(def->index + 1));
         }
      }
   }

   _mesa_hash_table_u64_destroy(buckets);
   free(next_in_bucket);
}

static bool
calculate_can_move_for_block(opt_preamble_ctx *ctx, nir_block *block)
{
   bool all_can_move = true;

   nir_foreach_instr(instr, block) {
      nir_def *def = nir_instr_def(instr);
      if (!def)
         continue;

      def_state *state = &ctx->states[def->index];
      state->can_move = can_move_instr(instr, ctx);
      all_can_move &= state->can_move;
   }

   return all_can_move;
}

static bool
instr_may_abort_loop_header(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_jump:
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      return true;
   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
         return true;
      default:
         return false;
      }
   default:
      return false;
   }
}

static bool
calculate_can_move_for_cf_list(opt_preamble_ctx *ctx, struct exec_list *list);

static bool
calculate_can_move_for_cf_node(opt_preamble_ctx *ctx, nir_cf_node *node);

static void
calculate_can_move_for_loop(opt_preamble_ctx *ctx, nir_loop *loop)
{
   /* The loop header (first block, before any jump/terminate/call) executes
    * unconditionally on iteration 0 whenever the loop is entered, so
    * non-speculatable instructions there can move without speculating past the
    * loop's own control flow (any enclosing uniform ifs are reconstructed by
    * analyze_speculation_for_cf_list). An immediately nested loop header
    * following a non-aborting header also runs unconditionally on iteration 0.
    * Everything after the first branch or abort stays conservatively marked as
    * non-uniform because an earlier break/continue may skip it.
    */
   nir_block *first = nir_loop_first_block(loop);
   bool bumped = false;

   nir_foreach_instr(instr, first) {
      if (!bumped && instr_may_abort_loop_header(instr)) {
         ctx->nonuniform_cf_nesting++;
         bumped = true;
      }
      nir_def *def = nir_instr_def(instr);
      if (!def)
         continue;
      ctx->states[def->index].can_move = can_move_instr(instr, ctx);
   }

   for (nir_cf_node *node = nir_cf_node_next(&first->cf_node); node != NULL;
        node = nir_cf_node_next(node)) {
      if (!bumped && node->type == nir_cf_node_loop) {
         calculate_can_move_for_loop(ctx, nir_cf_node_as_loop(node));
         ctx->nonuniform_cf_nesting++;
         bumped = true;
         continue;
      }
      if (!bumped) {
         ctx->nonuniform_cf_nesting++;
         bumped = true;
      }
      calculate_can_move_for_cf_node(ctx, node);
   }

   if (bumped)
      ctx->nonuniform_cf_nesting--;
}

static bool
calculate_can_move_for_cf_node(opt_preamble_ctx *ctx, nir_cf_node *node)
{
   switch (node->type) {
   case nir_cf_node_block:
      return calculate_can_move_for_block(ctx, nir_cf_node_as_block(node));

   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      bool uniform = can_move_src(&nif->condition, ctx);

      if (!uniform)
         ctx->nonuniform_cf_nesting++;

      bool if_can_move = uniform;
      if_can_move &= calculate_can_move_for_cf_list(ctx, &nif->then_list);
      if_can_move &= calculate_can_move_for_cf_list(ctx, &nif->else_list);

      if (!uniform)
         ctx->nonuniform_cf_nesting--;

      return if_can_move;
   }

   case nir_cf_node_loop:
      calculate_can_move_for_loop(ctx, nir_cf_node_as_loop(node));
      return false;

   default:
      UNREACHABLE("Unexpected CF node type");
   }
}

static bool
calculate_can_move_for_cf_list(opt_preamble_ctx *ctx, struct exec_list *list)
{
   bool all_can_move = true;

   foreach_list_typed(nir_cf_node, node, node, list) {
      all_can_move &= calculate_can_move_for_cf_node(ctx, node);
   }

   return all_can_move;
}

static void
replace_for_block(nir_builder *b, opt_preamble_ctx *ctx,
                  struct hash_table *remap_table, nir_block *block,
                  struct set *instr_set)
{
   nir_foreach_instr(instr, block) {
      nir_def *def = nir_instr_def(instr);
      if (!def)
         continue;

      /* Only replace what we actually need. This is a micro-optimization for
       * compile-time performance of regular instructions, but it's required for
       * correctness with phi nodes, since we might not reconstruct the
       * corresponding if.
       */
      if (!BITSET_TEST(ctx->reconstructed_defs, def->index))
         continue;

      def_state *state = &ctx->states[def->index];
      assert(state->can_move && "reconstructed => can_move");

      nir_instr *clone;

      if (instr->type == nir_instr_type_phi) {
         /* Phis are special since they can't be cloned with nir_instr_clone */
         nir_phi_instr *phi = nir_instr_as_phi(instr);

         nir_cf_node *nif_cf = nir_cf_node_prev(&block->cf_node);
         assert(nif_cf->type == nir_cf_node_if && "only if's are moveable");
         nir_if *nif = nir_cf_node_as_if(nif_cf);

         nir_block *then_block = nir_if_last_then_block(nif);
         nir_block *else_block = nir_if_last_else_block(nif);

         nir_def *then_def = NULL, *else_def = NULL;

         nir_foreach_phi_src(phi_src, phi) {
            if (phi_src->pred == then_block) {
               assert(then_def == NULL);
               then_def = phi_src->src.ssa;
            } else if (phi_src->pred == else_block) {
               assert(else_def == NULL);
               else_def = phi_src->src.ssa;
            } else {
               UNREACHABLE("Invalid predecessor for phi of if");
            }
         }

         assert(exec_list_length(&phi->srcs) == 2 && "only if's are movable");
         assert(then_def && else_def && "all sources seen");

         /* Remap */
         then_def = _mesa_hash_table_search(remap_table, then_def)->data;
         else_def = _mesa_hash_table_search(remap_table, else_def)->data;

         b->cursor =
            nir_before_block_after_phis(nir_cursor_current_block(b->cursor));

         nir_def *repl = nir_if_phi(b, then_def, else_def);
         clone = nir_def_instr(repl);

         _mesa_hash_table_insert(remap_table, &phi->def, repl);
      } else {
         clone = nir_instr_clone_deep(b->shader, instr, remap_table);
         nir_instr_set_speculated(clone);
         nir_instr *match = nir_instr_set_add_or_rewrite(instr_set, clone, NULL, NULL, NULL);
         if (match != NULL) {
            nir_def *match_def = nir_instr_def(match);
            _mesa_hash_table_insert(remap_table, def, match_def);
            nir_instr *old_clone = clone;
            clone = match;
            nir_instr_free(old_clone);
         } else {
            nir_builder_instr_insert(b, clone);
         }
      }

      if (clone->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(clone);
         if (tex->op == nir_texop_tex) {
            /* For maximum compatibility, replace normal textures with
             * textureGrad with a gradient of 0.
             * TODO: Handle txb somehow.
             */
            b->cursor = nir_before_instr(clone);

            nir_def *zero =
               nir_imm_zero(b, tex->coord_components - tex->is_array, 32);
            nir_tex_instr_add_src(tex, nir_tex_src_ddx, zero);
            nir_tex_instr_add_src(tex, nir_tex_src_ddy, zero);
            tex->op = nir_texop_txd;

            b->cursor = nir_after_instr(clone);
         }
      }

      state->cloned_instr = clone;
      state->cloned_unconditionally =
         clone->block->cf_node.parent == &b->impl->cf_node;
   }
}

static void
replace_for_cf_list(nir_builder *b, opt_preamble_ctx *ctx,
                    struct hash_table *remap_table, struct exec_list *list, struct set *instr_set)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         replace_for_block(b, ctx, remap_table, nir_cf_node_as_block(node), instr_set);
         break;
      }

      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);

         /* If we moved something that requires reconstructing the if, do so */
         if (_mesa_set_search(ctx->reconstructed_ifs, nif)) {
            assert(can_move_src(&nif->condition, ctx));

            struct hash_entry *entry =
               _mesa_hash_table_search(remap_table, nif->condition.ssa);
            assert(entry != NULL && "can_move condition, def dominates use");
            nir_def *remap_cond = entry->data;

            nir_if *reconstructed_nif = NULL;
            reconstructed_nif = nir_push_if(b, remap_cond);
            ctx->preamble_if_depth++;

            /* Make copies of the set when processing the then and else lists so
             * we can reuse existing instructions without carrying new
             * instructions forward.
             */
            struct set then_set;
            _mesa_set_copy(&then_set, instr_set, NULL);
            b->cursor = nir_before_cf_list(&reconstructed_nif->then_list);
            replace_for_cf_list(b, ctx, remap_table, &nif->then_list, &then_set);
            _mesa_set_fini(&then_set, NULL);

            struct set else_set;
            _mesa_set_copy(&else_set, instr_set, NULL);
            b->cursor = nir_before_cf_list(&reconstructed_nif->else_list);
            replace_for_cf_list(b, ctx, remap_table, &nif->else_list, &else_set);
            _mesa_set_fini(&else_set, NULL);

            ctx->preamble_if_depth--;
            nir_pop_if(b, reconstructed_nif);
            b->cursor = nir_after_cf_node(&reconstructed_nif->cf_node);
         } else {
            replace_for_cf_list(b, ctx, remap_table, &nif->then_list, instr_set);
            replace_for_cf_list(b, ctx, remap_table, &nif->else_list, instr_set);
         }

         break;
      }

      case nir_cf_node_loop: {
         /* We don't try to reconstruct loops */
         nir_loop *loop = nir_cf_node_as_loop(node);
         replace_for_cf_list(b, ctx, remap_table, &loop->body, instr_set);
         break;
      }

      default:
         UNREACHABLE("Unexpected CF node type");
      }
   }
}

/*
 * If an if-statement contains an instruction that cannot be speculated, the
 * if-statement must be reconstructed so we avoid the speculation. This applies
 * even for nested if-statements. Determine which if-statements must be
 * reconstructed for this reason by walking the program forward and looking
 * inside uniform if's.
 *
 * Returns whether the CF list contains a reconstructed instruction that would
 * otherwise be speculated, updating the reconstructed_ifs set. This depends on
 * reconstructed_defs being correctly set by analyze_reconstructed.
 */
static bool
analyze_speculation_for_cf_list(opt_preamble_ctx *ctx, struct exec_list *list)
{
   bool reconstruct_cf_list = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            nir_def *def = nir_instr_def(instr);
            if (!def)
               continue;

            if (!BITSET_TEST(ctx->reconstructed_defs, def->index))
               continue;

            if (!instr_can_speculate(instr)) {
               reconstruct_cf_list = true;
               break;
            }
         }

         break;
      }

      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);

         /* If we can move the if, we might need to reconstruct */
         if (can_move_src(&nif->condition, ctx)) {
            bool any = false;
            any |= analyze_speculation_for_cf_list(ctx, &nif->then_list);
            any |= analyze_speculation_for_cf_list(ctx, &nif->else_list);

            if (any)
               _mesa_set_add(ctx->reconstructed_ifs, nif);

            reconstruct_cf_list |= any;
         }

         break;
      }

      case nir_cf_node_loop: {
         /* We don't reconstruct loops, but non-speculatable instructions moved
          * out of a loop header still require reconstructing any enclosing
          * uniform ifs.
          */
         nir_loop *loop = nir_cf_node_as_loop(node);
         reconstruct_cf_list |=
            analyze_speculation_for_cf_list(ctx, &loop->body);
         break;
      }

      default:
         break;
      }
   }

   return reconstruct_cf_list;
}

static def_state *
slot_root(def_state *state)
{
   while (state->slot)
      state = state->slot;
   return state;
}

static void
join_slots(def_state *a, def_state *b)
{
   a = slot_root(a);
   b = slot_root(b);
   if (a != b)
      a->slot = b;
}

/* Candidates whose clones were merged use one store. */
static void
join_merged_clones(opt_preamble_ctx *ctx, unsigned num_defs)
{
   struct hash_table clones;
   _mesa_pointer_hash_table_init(&clones, NULL);

   for (unsigned i = 0; i < num_defs; i++) {
      def_state *state = &ctx->states[i];
      if (!state->may_replace)
         continue;

      assert(state->cloned_instr);
      struct hash_entry *entry =
         _mesa_hash_table_search(&clones, state->cloned_instr);
      if (entry)
         join_slots(state, entry->data);
      else
         _mesa_hash_table_insert(&clones, state->cloned_instr, state);
   }

   _mesa_hash_table_fini(&clones, NULL);
}

/* Find the components of each movable definition that the main shader reads
 * once the replaced definitions, and what only they needed, are gone.
 *
 * The users of a movable definition that are movable themselves come after it
 * in program order (can_move_instr() refuses the phis of loops), so one
 * backward walk is enough.
 */
static void
gather_components_read(opt_preamble_ctx *ctx, nir_function_impl *impl)
{
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !ctx->states[def->index].can_move)
            continue;

         nir_component_mask_t read = 0;
         nir_foreach_use_including_if(use, def) {
            if (nir_src_is_if(use)) {
               read |= 1;
               continue;
            }

            nir_def *use_def = nir_instr_def(nir_src_use_instr(use));
            if (use_def && ctx->states[use_def->index].can_move &&
                !ctx->states[use_def->index].stays)
               continue;

            read |= nir_src_components_read(use);
         }

         def_state *state = &ctx->states[def->index];
         state->stays = read && !state->replaced;
         state->components = read;
      }
   }
}

/* Store only the components that are read. Every definition of a slot loads
 * from the same store, so a slot has what any of them needs.
 */
static void
trim_candidates(opt_preamble_ctx *ctx, nir_function_impl *impl,
                unsigned num_defs)
{
   gather_components_read(ctx, impl);

   for (unsigned i = 0; i < num_defs; i++) {
      def_state *state = &ctx->states[i];
      if (state->may_replace)
         slot_root(state)->components |= state->components;
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;

         def_state *state = &ctx->states[def->index];
         if (!state->may_replace)
            continue;

         /* The backend can place narrow values and the other classes by rules
          * that depend on the whole definition. Leave those as they are.
          */
         const unsigned num_components = def->num_components;
         nir_component_mask_t components = slot_root(state)->components;
         if (!components || def->bit_size < 32 ||
             state->orig_class != nir_preamble_class_general ||
             state->full_size % num_components)
            components = nir_component_mask(num_components);

         state->components = components;
         state->size = state->full_size / num_components *
                       util_bitcount(components);
         if (components == nir_component_mask(num_components))
            state->size = state->full_size;
      }
   }
}

typedef struct {
   unsigned start;
   unsigned end;
} storage_gap;

/* Give storage to as many candidates as fit, in order. Returns their number. */
static unsigned
assign_storage(const opt_preamble_ctx *ctx, def_state **candidates,
               unsigned num_candidates, bool multiple_classes, unsigned *size,
               storage_gap *gaps, unsigned *num_gaps, unsigned max_gaps,
               unsigned *general_prefix_end)
{
   const nir_opt_preamble_options *options = ctx->options;
   unsigned num_replaced = 0;
   struct hash_table slots;
   _mesa_pointer_hash_table_init(&slots, NULL);

   if (num_gaps)
      *num_gaps = 0;
   if (general_prefix_end)
      *general_prefix_end = num_candidates;

   for (unsigned i = 0; i < num_candidates; i++) {
      candidates[i]->replaced = false;
      candidates[i]->class = candidates[i]->orig_class;
   }

   bool general_full = false;

   for (unsigned i = 0; i < num_candidates; i++) {
      def_state *state = candidates[i];
      nir_preamble_class c = state->orig_class;
      assert(state->cloned_instr);

      /* Reuse the storage of a candidate with the same clone. */
      struct hash_entry *entry =
         _mesa_hash_table_search(&slots, state->cloned_instr);
      if (entry) {
         const def_state *first = entry->data;
         state->offset = first->offset;
         state->class = first->class;
      } else {
         assert(c < ARRAY_SIZE(options->preamble_storage_size));

         if (c == nir_preamble_class_general) {
            if (general_full) {
               if (!multiple_classes)
                  break;
               continue;
            }

            const unsigned prev_size = size[c];
            const unsigned aligned = ALIGN_POT(prev_size, state->align);
            if (aligned + state->size > options->preamble_storage_size[c]) {
               if (!general_full && general_prefix_end)
                  *general_prefix_end = i;
               general_full = true;
               if (!multiple_classes)
                  break;
               continue;
            }

            if (gaps && num_gaps && aligned > prev_size &&
                *num_gaps < max_gaps) {
               gaps[(*num_gaps)++] = (storage_gap){
                  .start = prev_size,
                  .end = aligned,
               };
            }

            state->class = c;
            state->offset = aligned;
            size[c] = aligned + state->size;
         } else {
            const unsigned prev_size = size[c];
            const unsigned aligned = ALIGN_POT(prev_size, state->align);
            if (aligned + state->size <= options->preamble_storage_size[c]) {
               state->class = c;
               state->offset = aligned;
               size[c] = aligned + state->size;
            } else {
               /* Try falling back on the default class. */
               if (general_full)
                  continue;

               const unsigned prev_gen = size[nir_preamble_class_general];
               const unsigned aligned_gen =
                  ALIGN_POT(prev_gen, state->align);
               if (aligned_gen + state->size >
                   options->preamble_storage_size[nir_preamble_class_general]) {
                  if (!general_full && general_prefix_end)
                     *general_prefix_end = i;
                  general_full = true;
                  continue;
               }

               if (gaps && num_gaps && aligned_gen > prev_gen &&
                   *num_gaps < max_gaps) {
                  gaps[(*num_gaps)++] = (storage_gap){
                     .start = prev_gen,
                     .end = aligned_gen,
                  };
               }

               state->class = nir_preamble_class_general;
               state->offset = aligned_gen;
               size[nir_preamble_class_general] = aligned_gen + state->size;
            }
         }

         _mesa_hash_table_insert(&slots, state->cloned_instr, state);
      }

      state->replaced = true;
      num_replaced++;
   }

   _mesa_hash_table_fini(&slots, NULL);
   return num_replaced;
}

/* Compute which movable definitions still have a non-replaced consumer in main,
 * without modifying any candidate's finalized component mask.
 */
static void
compute_stays_only(opt_preamble_ctx *ctx, nir_function_impl *impl)
{
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !ctx->states[def->index].can_move)
            continue;

         bool used = false;
         nir_foreach_use_including_if(use, def) {
            if (nir_src_is_if(use)) {
               used = true;
               break;
            }

            nir_def *use_def = nir_instr_def(nir_src_use_instr(use));
            if (use_def && ctx->states[use_def->index].can_move &&
                !ctx->states[use_def->index].stays)
               continue;

            used = true;
            break;
         }

         def_state *state = &ctx->states[def->index];
         state->stays = used && !state->replaced;
      }
   }
}

/* After monotonic prefix allocation and trimming have converged for a single
 * storage class, backfill alignment padding gaps and any remaining tail space
 * with lower-priority candidates that fit without evicting anything already
 * assigned. Also let unreplaced candidates whose clone was already assigned
 * reuse that slot at zero extra cost.
 */
static void
fill_storage_gaps(opt_preamble_ctx *ctx, nir_function_impl *impl,
                  def_state **candidates, unsigned num_candidates, bool trim,
                  unsigned *size, storage_gap *gaps, unsigned *num_gaps_ptr,
                  unsigned max_gaps)
{
   unsigned num_gaps = *num_gaps_ptr;
   const unsigned limit =
      ctx->options->preamble_storage_size[nir_preamble_class_general];

   struct hash_table slots;
   _mesa_pointer_hash_table_init(&slots, NULL);

   bool any_unreplaced = false;
   for (unsigned i = 0; i < num_candidates; i++) {
      def_state *state = candidates[i];
      if (state->replaced) {
         _mesa_hash_table_insert(&slots, state->cloned_instr, state);
      } else {
         any_unreplaced = true;
      }
   }

   if (!any_unreplaced) {
      _mesa_hash_table_fini(&slots, NULL);
      return;
   }

   /* When trimming is active, skip unreplaced candidates whose uses in main
    * were already completely eliminated by the assigned prefix.
    */
   if (trim) {
      for (unsigned j = 0; j < impl->ssa_alloc; j++) {
         if (ctx->states[j].leader)
            ctx->states[j].replaced = ctx->states[j].leader->replaced;
      }
      compute_stays_only(ctx, impl);
      for (unsigned j = 0; j < impl->ssa_alloc; j++) {
         def_state *state = &ctx->states[j];
         if (state->may_replace && state->stays)
            slot_root(state)->stays = true;
      }
   }

   for (unsigned i = 0; i < num_candidates; i++) {
      def_state *state = candidates[i];
      if (state->replaced)
         continue;
      if (trim && !slot_root(state)->stays)
         continue;

      assert(state->cloned_instr);
      struct hash_entry *entry =
         _mesa_hash_table_search(&slots, state->cloned_instr);
      if (entry) {
         const def_state *first = entry->data;
         state->offset = first->offset;
         state->class = first->class;
         state->replaced = true;
         continue;
      }

      /* Try alignment padding gaps first. */
      bool placed = false;
      for (unsigned g = 0; g < num_gaps; g++) {
         const unsigned off = ALIGN_POT(gaps[g].start, state->align);
         if (off + state->size > gaps[g].end)
            continue;

         const unsigned tail_start = off + state->size;
         const unsigned gap_start = gaps[g].start;
         const unsigned gap_end = gaps[g].end;

         if (off > gap_start && tail_start < gap_end) {
            gaps[g].end = off;
            if (num_gaps < max_gaps) {
               gaps[num_gaps++] = (storage_gap){
                  .start = tail_start,
                  .end = gap_end,
               };
            }
         } else if (off > gap_start) {
            gaps[g].end = off;
         } else {
            gaps[g].start = tail_start;
         }

         state->class = nir_preamble_class_general;
         state->offset = off;
         state->replaced = true;
         _mesa_hash_table_insert(&slots, state->cloned_instr, state);
         placed = true;
         break;
      }

      if (placed)
         continue;

      /* Otherwise try remaining tail space up to the storage limit. */
      const unsigned prev_size = size[nir_preamble_class_general];
      const unsigned off = ALIGN_POT(prev_size, state->align);
      if (off + state->size <= limit) {
         if (off > prev_size && num_gaps < max_gaps) {
            gaps[num_gaps++] = (storage_gap){
               .start = prev_size,
               .end = off,
            };
         }
         state->class = nir_preamble_class_general;
         state->offset = off;
         size[nir_preamble_class_general] = off + state->size;
         state->replaced = true;
         _mesa_hash_table_insert(&slots, state->cloned_instr, state);
      }
   }

   *num_gaps_ptr = num_gaps;
   _mesa_hash_table_fini(&slots, NULL);
}

static void
run_allocation_rounds(opt_preamble_ctx *ctx, nir_function_impl *impl,
                      def_state **candidates, unsigned num_candidates,
                      bool multiple_classes, bool trim,
                      const unsigned *initial_size, unsigned *size,
                      storage_gap *gaps, unsigned *num_gaps,
                      unsigned max_gaps, unsigned *general_prefix_end)
{
   const unsigned size_count =
      multiple_classes ? nir_preamble_num_classes : 1;
   memcpy(size, initial_size, size_count * sizeof(*size));

   unsigned num_replaced =
      assign_storage(ctx, candidates, num_candidates, multiple_classes, size,
                     gaps, num_gaps, max_gaps, general_prefix_end);

   for (unsigned i = 0; trim && i < 4; i++) {
      for (unsigned j = 0; j < impl->ssa_alloc; j++) {
         if (ctx->states[j].leader)
            ctx->states[j].replaced = ctx->states[j].leader->replaced;
      }

      const unsigned prev_replaced = num_replaced;
      trim_candidates(ctx, impl, impl->ssa_alloc);
      memcpy(size, initial_size, size_count * sizeof(*size));
      num_replaced = assign_storage(ctx, candidates, num_candidates,
                                    multiple_classes, size, gaps, num_gaps,
                                    max_gaps, general_prefix_end);
      assert(num_replaced >= prev_replaced);
      if (num_replaced == prev_replaced)
         break;
   }

   fill_storage_gaps(ctx, impl, candidates, num_candidates, trim, size,
                     gaps, num_gaps, max_gaps);
}

struct stay_val_accum {
   const opt_preamble_ctx *ctx;
   const unsigned *stay_users;
   const float *stay_val;
   float sum;
};

static bool
accum_stay_src_val(nir_src *src, void *data)
{
   struct stay_val_accum *acc = data;
   const unsigned s = src->ssa->index;
   const def_state *src_state = &acc->ctx->states[s];
   if (src_state->can_move && src_state->stays && !src_state->must_stay &&
       !src_state->candidate && acc->stay_users[s] > 0) {
      acc->sum += acc->stay_val[s] / acc->stay_users[s];
   }
   return true;
}

struct promoted_ancestor {
   nir_def *def;
   float stay_val;
   float benefit;
   float density;
   unsigned full_size;
   unsigned eff_size;
   unsigned align;
   nir_preamble_class class;
   nir_component_mask_t components;
};

static int
promoted_ancestor_sort(const void *a_, const void *b_)
{
   const struct promoted_ancestor *a = a_;
   const struct promoted_ancestor *b = b_;
   if (a->density < b->density)
      return 1;
   if (a->density > b->density)
      return -1;
   if (a->def->index < b->def->index)
      return -1;
   if (a->def->index > b->def->index)
      return 1;
   return 0;
}

static bool
instr_is_trivial_pack_or_move(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   switch (nir_instr_as_alu(instr)->op) {
   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_pack_32_2x16_split:
   case nir_op_pack_32_2x16:
   case nir_op_pack_64_2x32_split:
   case nir_op_pack_64_2x32:
   case nir_op_unpack_64_2x32_split_x:
   case nir_op_unpack_64_2x32_split_y:
   case nir_op_unpack_32_2x16_split_x:
   case nir_op_unpack_32_2x16_split_y:
      return true;
   default:
      return false;
   }
}

struct cone_walk_ctx {
   const opt_preamble_ctx *ctx;
   const unsigned *uncovered_users;
   const bool *evicted_alive;
   uint32_t *cone_gen;
   uint32_t cur_cone_gen;
   unsigned *temp_rem;
   unsigned *stack;
   unsigned sp;
   unsigned *cone_nodes;
   unsigned num_cone_nodes;
   unsigned cap;
};

static bool
push_cone_src(nir_src *src, void *data)
{
   struct cone_walk_ctx *c = data;
   const unsigned s = src->ssa->index;
   const def_state *st = &c->ctx->states[s];
   if (!st->can_move || !st->stays || c->uncovered_users[s] == 0 ||
       c->evicted_alive[s])
      return true;

   if (c->cone_gen[s] != c->cur_cone_gen) {
      c->cone_gen[s] = c->cur_cone_gen;
      c->temp_rem[s] = c->uncovered_users[s];
   }
   if (c->temp_rem[s] > 0) {
      c->temp_rem[s]--;
      if (c->temp_rem[s] == 0 && c->sp < c->cap) {
         c->stack[c->sp++] = s;
         c->cone_nodes[c->num_cone_nodes++] = s;
      }
   }
   return true;
}

static float
compute_killed_cone(const opt_preamble_ctx *ctx, nir_def *const *defs_by_idx,
                    const unsigned *uncovered_users, const bool *evicted_alive,
                    nir_def *root, uint32_t *cone_gen, uint32_t *cur_cone_gen_ptr,
                    unsigned *temp_rem, unsigned *stack, unsigned *cone_nodes,
                    unsigned cap, unsigned *num_cone_nodes_out)
{
   const uint32_t cur_gen = ++(*cur_cone_gen_ptr);
   struct cone_walk_ctx c = {
      .ctx = ctx,
      .uncovered_users = uncovered_users,
      .evicted_alive = evicted_alive,
      .cone_gen = cone_gen,
      .cur_cone_gen = cur_gen,
      .temp_rem = temp_rem,
      .stack = stack,
      .sp = 0,
      .cone_nodes = cone_nodes,
      .num_cone_nodes = 0,
      .cap = cap,
   };

   const unsigned r = root->index;
   cone_gen[r] = cur_gen;
   temp_rem[r] = 0;
   c.stack[c.sp++] = r;
   c.cone_nodes[c.num_cone_nodes++] = r;

   while (c.sp > 0) {
      const unsigned idx = c.stack[--c.sp];
      nir_def *def = defs_by_idx[idx];
      if (!def)
         continue;
      nir_foreach_src(nir_def_instr(def), push_cone_src, &c);
   }

   float saved_cost = 0.0f;
   for (unsigned i = 0; i < c.num_cone_nodes; i++) {
      nir_def *def = defs_by_idx[c.cone_nodes[i]];
      if (def)
         saved_cost += get_instr_cost(nir_def_instr(def), ctx->options);
   }
   *num_cone_nodes_out = c.num_cone_nodes;
   return saved_cost;
}

struct resurrect_walk_ctx {
   const opt_preamble_ctx *ctx;
   const bool *evicted_alive;
   const uint32_t *cone_gen;
   uint32_t cur_cone_gen;
   const unsigned *temp_rem;
   uint32_t *visit_gen;
   uint32_t gen;
   unsigned *stack;
   unsigned sp;
   unsigned *out_nodes;
   unsigned num_out_nodes;
   unsigned cap;
};

static bool
push_resurrect_src(nir_src *src, void *data)
{
   struct resurrect_walk_ctx *w = data;
   const unsigned s = src->ssa->index;
   if (w->visit_gen[s] == w->gen || w->evicted_alive[s])
      return true;
   const def_state *st = &w->ctx->states[s];
   if (!st->can_move || st->replaced)
      return true;
   /* A staying node resurrects if promoting the candidate ancestor would
    * otherwise have killed it. */
   const bool killed_by_promo =
      w->cone_gen && w->cone_gen[s] == w->cur_cone_gen && w->temp_rem[s] == 0;
   if (st->stays && !killed_by_promo)
      return true;
   w->visit_gen[s] = w->gen;
   if (w->sp < w->cap) {
      w->stack[w->sp++] = s;
      if (w->out_nodes)
         w->out_nodes[w->num_out_nodes++] = s;
   }
   return true;
}

static float
resurrect_cost_for_candidate(const opt_preamble_ctx *ctx,
                             nir_def *const *defs_by_idx,
                             const int *group_head, const int *group_next,
                             const bool *evicted_alive,
                             const uint32_t *cone_gen, uint32_t cur_cone_gen,
                             const unsigned *temp_rem, def_state *cand,
                             uint32_t *visit_gen, uint32_t gen,
                             unsigned *stack, unsigned *out_nodes,
                             unsigned *num_out_nodes, unsigned cap)
{
   struct resurrect_walk_ctx w = {
      .ctx = ctx,
      .evicted_alive = evicted_alive,
      .cone_gen = cone_gen,
      .cur_cone_gen = cur_cone_gen,
      .temp_rem = temp_rem,
      .visit_gen = visit_gen,
      .gen = gen,
      .stack = stack,
      .sp = 0,
      .out_nodes = out_nodes,
      .num_out_nodes = num_out_nodes ? *num_out_nodes : 0,
      .cap = cap,
   };

   const unsigned cand_idx = (unsigned)(cand - ctx->states);
   if (visit_gen[cand_idx] != gen && !evicted_alive[cand_idx]) {
      visit_gen[cand_idx] = gen;
      w.stack[w.sp++] = cand_idx;
      if (w.out_nodes)
         w.out_nodes[w.num_out_nodes++] = cand_idx;
   }

   if (group_head) {
      for (int m = group_head[cand_idx]; m >= 0; m = group_next[m]) {
         if (visit_gen[m] != gen && !evicted_alive[m] && w.sp < w.cap) {
            visit_gen[m] = gen;
            w.stack[w.sp++] = (unsigned)m;
            if (w.out_nodes)
               w.out_nodes[w.num_out_nodes++] = (unsigned)m;
         }
      }
   }

   float cost = 0.0f;
   while (w.sp > 0) {
      const unsigned idx = w.stack[--w.sp];
      nir_def *def = defs_by_idx[idx];
      if (!def)
         continue;
      nir_instr *instr = nir_def_instr(def);
      cost += get_instr_cost(instr, ctx->options);
      nir_foreach_src(instr, push_resurrect_src, &w);
   }
   if (num_out_nodes)
      *num_out_nodes = w.num_out_nodes;
   return cost;
}

struct anc_check_ctx {
   const opt_preamble_ctx *ctx;
   const bool *promoted;
   uint32_t *visit_gen;
   uint32_t gen;
   unsigned *stack;
   unsigned sp;
   unsigned cap;
   bool found;
};

static bool
push_staying_src(nir_src *src, void *data)
{
   struct anc_check_ctx *w = data;
   const unsigned s = src->ssa->index;
   if (w->promoted[s]) {
      w->found = true;
      return false;
   }
   if (w->visit_gen[s] == w->gen)
      return true;
   const def_state *st = &w->ctx->states[s];
   if (!st->can_move || !st->stays)
      return true;
   w->visit_gen[s] = w->gen;
   if (w->sp < w->cap)
      w->stack[w->sp++] = s;
   return true;
}

static bool
has_promoted_staying_ancestor(const opt_preamble_ctx *ctx,
                              nir_def *const *defs_by_idx,
                              const bool *promoted, nir_def *root,
                              uint32_t *visit_gen, uint32_t *gen_ptr,
                              unsigned *stack, unsigned cap)
{
   const uint32_t gen = ++(*gen_ptr);
   struct anc_check_ctx w = {
      .ctx = ctx,
      .promoted = promoted,
      .visit_gen = visit_gen,
      .gen = gen,
      .stack = stack,
      .sp = 0,
      .cap = cap,
      .found = false,
   };

   visit_gen[root->index] = gen;
   w.stack[w.sp++] = root->index;

   while (w.sp > 0 && !w.found) {
      const unsigned idx = w.stack[--w.sp];
      nir_def *def = defs_by_idx[idx];
      if (!def)
         continue;
      nir_foreach_src(nir_def_instr(def), push_staying_src, &w);
   }
   return w.found;
}

struct cover_ctx {
   const opt_preamble_ctx *ctx;
   unsigned *uncovered_users;
   unsigned *stack;
   unsigned sp;
   unsigned cap;
};

static bool
decrement_staying_src(nir_src *src, void *data)
{
   struct cover_ctx *c = data;
   const unsigned s = src->ssa->index;
   const def_state *st = &c->ctx->states[s];
   if (!st->can_move || !st->stays || c->uncovered_users[s] == 0)
      return true;
   c->uncovered_users[s]--;
   if (c->uncovered_users[s] == 0 && c->sp < c->cap)
      c->stack[c->sp++] = s;
   return true;
}

static void
mark_staying_cone_covered(const opt_preamble_ctx *ctx,
                          nir_def *const *defs_by_idx,
                          unsigned *uncovered_users, nir_def *root,
                          unsigned *stack, unsigned cap)
{
   struct cover_ctx c = {
      .ctx = ctx,
      .uncovered_users = uncovered_users,
      .stack = stack,
      .sp = 0,
      .cap = cap,
   };
   c.stack[c.sp++] = root->index;
   while (c.sp > 0) {
      const unsigned idx = c.stack[--c.sp];
      nir_def *def = defs_by_idx[idx];
      if (!def)
         continue;
      nir_foreach_src(nir_def_instr(def), decrement_staying_src, &c);
   }
}

static bool
try_place_in_gaps_or_tail(unsigned *size, unsigned limit, storage_gap *gaps,
                          unsigned *num_gaps_ptr, unsigned max_gaps,
                          unsigned alloc_size, unsigned align,
                          unsigned *out_offset)
{
   unsigned num_gaps = *num_gaps_ptr;
   for (unsigned g = 0; g < num_gaps; g++) {
      const unsigned off = ALIGN_POT(gaps[g].start, align);
      if (off + alloc_size > gaps[g].end)
         continue;

      const unsigned tail_start = off + alloc_size;
      const unsigned gap_start = gaps[g].start;
      const unsigned gap_end = gaps[g].end;

      if (off > gap_start && tail_start < gap_end) {
         gaps[g].end = off;
         if (num_gaps < max_gaps) {
            gaps[num_gaps++] = (storage_gap){
               .start = tail_start,
               .end = gap_end,
            };
         }
      } else if (off > gap_start) {
         gaps[g].end = off;
      } else {
         gaps[g].start = tail_start;
      }

      *num_gaps_ptr = num_gaps;
      *out_offset = off;
      return true;
   }

   const unsigned prev_size = size[nir_preamble_class_general];
   const unsigned off = ALIGN_POT(prev_size, align);
   if (off + alloc_size <= limit) {
      if (off > prev_size && num_gaps < max_gaps) {
         gaps[num_gaps++] = (storage_gap){
            .start = prev_size,
            .end = off,
         };
      }
      size[nir_preamble_class_general] = off + alloc_size;
      *num_gaps_ptr = num_gaps;
      *out_offset = off;
      return true;
   }

   return false;
}

static bool
instr_is_memory_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ssbo_intel:
   case nir_intrinsic_load_ssbo_ir3:
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_bounded:
   case nir_intrinsic_load_global_constant_bounded:
   case nir_intrinsic_load_global_constant_offset:
   case nir_intrinsic_load_global_offset:
   case nir_intrinsic_load_constant:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_agx:
   case nir_intrinsic_load_buffer_amd:
   case nir_intrinsic_load_const_ir3:
   case nir_intrinsic_load_deref:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_uniform:
      return true;
   default:
      return false;
   }
}

static bool
instr_is_buffer_descriptor_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return nir_intrinsic_has_access(intr) &&
          (nir_intrinsic_access(intr) & ACCESS_BUFFER_DESCRIPTOR_AGX);
}

static bool
instr_is_address_chain_alu(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   switch (nir_instr_as_alu(instr)->op) {
   case nir_op_mov:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_u2u64:
   case nir_op_i2i64:
   case nir_op_u2u32:
   case nir_op_i2i32:
   case nir_op_pack_64_2x32_split:
   case nir_op_pack_64_2x32:
      return true;
   default:
      return false;
   }
}

static bool
all_staying_uses_feed_only_mem_loads(const opt_preamble_ctx *ctx,
                                     const nir_def *def, unsigned depth)
{
   if (depth > 3)
      return false;

   bool saw_use = false;
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *use_instr = nir_src_use_instr(use);
      nir_def *ud = nir_instr_def(use_instr);
      if (ud && ctx->states[ud->index].can_move && !ctx->states[ud->index].stays)
         continue;
      saw_use = true;
      if (instr_is_memory_load(use_instr))
         continue;
      if (ud && instr_is_address_chain_alu(use_instr) &&
          all_staying_uses_feed_only_mem_loads(ctx, ud, depth + 1))
         continue;
      return false;
   }
   return saw_use;
}

static bool
candidate_protected_from_eviction(const nir_def *def)
{
   if (!def)
      return true;
   if (def->bit_size == 64)
      return true;
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
       intr->intrinsic == nir_intrinsic_bindless_sampler_agx)
      return true;
   return nir_intrinsic_has_access(intr) &&
          (nir_intrinsic_access(intr) & ACCESS_BUFFER_DESCRIPTOR_AGX);
}

struct evicted_dep_ctx {
   const opt_preamble_ctx *ctx;
   bool *evicted_alive;
   unsigned *stack;
   unsigned sp;
   unsigned cap;
};

static bool
push_evicted_staying_src(nir_src *src, void *data)
{
   struct evicted_dep_ctx *w = data;
   const unsigned s = src->ssa->index;
   if (w->evicted_alive[s])
      return true;
   const def_state *st = &w->ctx->states[s];
   if (!st->can_move || !st->stays)
      return true;
   w->evicted_alive[s] = true;
   if (w->sp < w->cap)
      w->stack[w->sp++] = s;
   return true;
}

static void
mark_evicted_staying_deps(const opt_preamble_ctx *ctx,
                          nir_def *const *defs_by_idx, bool *evicted_alive,
                          const unsigned *res_nodes, unsigned num_res_nodes,
                          unsigned *stack, unsigned cap)
{
   struct evicted_dep_ctx w = {
      .ctx = ctx,
      .evicted_alive = evicted_alive,
      .stack = stack,
      .sp = 0,
      .cap = cap,
   };

   for (unsigned i = 0; i < num_res_nodes; i++) {
      const unsigned idx = res_nodes[i];
      evicted_alive[idx] = true;
      if (w.sp < w.cap)
         w.stack[w.sp++] = idx;
   }

   while (w.sp > 0) {
      const unsigned idx = w.stack[--w.sp];
      nir_def *def = defs_by_idx[idx];
      if (!def)
         continue;
      nir_foreach_src(nir_def_instr(def), push_evicted_staying_src, &w);
   }
}

/* When preamble storage saturates and leaves candidates unreplaced in main,
 * their shared upstream ancestors (uniform if/else phis, UBO/constant loads,
 * uniform branch conditions) were originally skipped as candidates because all
 * their uses were movable. Those ancestors are already reconstructed and cloned
 * in the preamble under exact uniform control flow and speculation guards.
 *
 * Promote high-density staying ancestors in two phases:
 *   (A) Evicting promotion (restricted to uniform if/else phis): promote a
 *       uniform phi that eliminates a uniform control-flow diamond and its
 *       loads from main when it decisively beats the true resurrection cost of
 *       the lowest-density unprotected replaced general tail (> 1.5x margin),
 *       triggering a clean full re-allocation so component trimming stays
 *       exact;
 *   (B) Zero-eviction backfill: place remaining staying non-candidate
 *       ancestors into leftover alignment gaps or unused tail space (or reuse
 *       an already-stored candidate clone) with zero evictions.
 */
static void
promote_saturated_ancestors(opt_preamble_ctx *ctx, nir_function_impl *impl,
                            def_state ***candidates_ptr,
                            unsigned *num_candidates_ptr,
                            unsigned general_prefix_end,
                            bool multiple_classes, bool *trim_ptr,
                            const unsigned *initial_size, unsigned *size,
                            storage_gap *gaps, unsigned *num_gaps_ptr,
                            unsigned max_gaps)
{
   def_state **candidates = *candidates_ptr;
   unsigned num_candidates = *num_candidates_ptr;

   bool any_unreplaced = false;
   for (unsigned i = 0; i < num_candidates; i++) {
      if (!candidates[i]->replaced) {
         any_unreplaced = true;
         break;
      }
   }
   if (!any_unreplaced)
      return;

   const nir_opt_preamble_options *options = ctx->options;
   const unsigned n = impl->ssa_alloc;
   const unsigned limit =
      options->preamble_storage_size[nir_preamble_class_general];

   for (unsigned j = 0; j < n; j++) {
      if (ctx->states[j].leader)
         ctx->states[j].replaced = ctx->states[j].leader->replaced;
   }
   compute_stays_only(ctx, impl);

   nir_def **defs_by_idx = calloc(n, sizeof(*defs_by_idx));
   unsigned *stay_users = calloc(n, sizeof(*stay_users));
   float *stay_val = calloc(n, sizeof(*stay_val));
   nir_component_mask_t *stay_comps = calloc(n, sizeof(*stay_comps));

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;
         defs_by_idx[def->index] = def;
         def_state *state = &ctx->states[def->index];
         if (!state->can_move || !state->stays)
            continue;

         unsigned users = 0;
         nir_component_mask_t read = 0;
         nir_foreach_use_including_if(use, def) {
            if (nir_src_is_if(use)) {
               users++;
               read |= 1;
               continue;
            }
            nir_def *ud = nir_instr_def(nir_src_use_instr(use));
            if (ud && ctx->states[ud->index].can_move &&
                !ctx->states[ud->index].stays)
               continue;
            users++;
            read |= nir_src_components_read(use);
         }
         stay_users[def->index] = users;
         stay_comps[def->index] = read;
      }
   }

   /* Forward-propagate staying cone cost in topological (program) order. */
   unsigned promo_cap = 64;
   unsigned num_promos = 0;
   struct promoted_ancestor *promos = malloc(promo_cap * sizeof(*promos));

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;
         def_state *state = &ctx->states[def->index];
         if (!state->can_move || !state->stays || state->must_stay)
            continue;

         struct stay_val_accum acc = {
            .ctx = ctx,
            .stay_users = stay_users,
            .stay_val = stay_val,
            .sum = get_instr_cost(instr, options),
         };
         nir_foreach_src(instr, accum_stay_src_val, &acc);
         stay_val[def->index] = acc.sum;

         if (state->may_replace || !state->cloned_instr ||
             instr->type == nir_instr_type_load_const ||
             instr->type == nir_instr_type_undef ||
             avoid_instr(instr, options))
            continue;

         /* Do not cut right below an un-hoisted memory/descriptor load by
          * promoting a pure address/index ALU whose only staying consumers are
          * memory loads: the load still executes in main and shortening its
          * address chain can hurt downstream rematerialization heuristics. */
         if (instr->type == nir_instr_type_alu &&
             all_staying_uses_feed_only_mem_loads(ctx, def, 0))
            continue;

         const float benefit =
            acc.sum - options->rewrite_cost_cb(def, options->cb_data);
         if (acc.sum <= 0.0f || benefit <= 0.0f)
            continue;

         unsigned u_size = 0, u_align = 0;
         nir_preamble_class u_class = nir_preamble_class_general;
         options->def_size(def, &u_size, &u_align, &u_class);
         if (u_size == 0)
            continue;
         if (!multiple_classes && u_class != nir_preamble_class_general)
            continue;

         nir_component_mask_t comps = nir_component_mask(def->num_components);
         unsigned eff_size = u_size;
         if (options->trim_unused_components && def->num_components > 1 &&
             def->bit_size >= 32 && u_class == nir_preamble_class_general &&
             u_size % def->num_components == 0 && stay_comps[def->index]) {
            comps = stay_comps[def->index];
            eff_size = u_size / def->num_components * util_bitcount(comps);
            if (comps == nir_component_mask(def->num_components))
               eff_size = u_size;
         }

         /* Avoid promoting a partial/trimmed buffer-descriptor slice (e.g. a
          * lone .z size component) out of main while the descriptor's users
          * stay behind. */
         if (instr_is_buffer_descriptor_load(instr) &&
             comps != nir_component_mask(def->num_components))
            continue;

         const unsigned class_limit =
            u_class == nir_preamble_class_general
               ? limit
               : MAX2(options->preamble_storage_size[u_class], limit);
         if (eff_size == 0 || eff_size > class_limit)
            continue;

         if (num_promos == promo_cap) {
            promo_cap *= 2;
            promos = realloc(promos, promo_cap * sizeof(*promos));
         }
         promos[num_promos++] = (struct promoted_ancestor){
            .def = def,
            .stay_val = acc.sum,
            .benefit = benefit,
            .density = acc.sum / eff_size,
            .full_size = u_size,
            .eff_size = eff_size,
            .align = u_align,
            .class = u_class,
            .components = comps,
         };
      }
   }

   if (num_promos == 0) {
      free(promos);
      free(defs_by_idx);
      free(stay_users);
      free(stay_val);
      free(stay_comps);
      return;
   }

   qsort(promos, num_promos, sizeof(*promos), promoted_ancestor_sort);

   /* Build leader -> member chains for share_equal_values resurrection cost. */
   int *group_head = NULL;
   int *group_next = NULL;
   if (options->share_equal_values) {
      group_head = malloc(n * sizeof(*group_head));
      group_next = malloc(n * sizeof(*group_next));
      for (unsigned j = 0; j < n; j++) {
         group_head[j] = -1;
         group_next[j] = -1;
      }
      for (unsigned j = 0; j < n; j++) {
         if (ctx->states[j].leader) {
            const unsigned l = (unsigned)(ctx->states[j].leader - ctx->states);
            group_next[j] = group_head[l];
            group_head[l] = (int)j;
         }
      }
   }

   /* Collect unique-slot replaced general candidates from the contiguous
    * assign_storage prefix ONLY (never gap-filled low-density tail items!),
    * and map all already-replaced cloned instructions. */
   def_state **unique_gen = malloc(num_candidates * sizeof(*unique_gen));
   unsigned num_unique_gen = 0;
   struct hash_table replaced_clones;
   _mesa_pointer_hash_table_init(&replaced_clones, NULL);

   for (unsigned i = 0; i < num_candidates; i++) {
      def_state *st = candidates[i];
      if (!st->replaced)
         continue;
      if (_mesa_hash_table_search(&replaced_clones, st->cloned_instr))
         continue;
      _mesa_hash_table_insert(&replaced_clones, st->cloned_instr, st);
      if (i < general_prefix_end && st->class == nir_preamble_class_general)
         unique_gen[num_unique_gen++] = st;
   }
   for (unsigned j = 0; j < n; j++) {
      def_state *st = &ctx->states[j];
      if (!st->leader || !st->replaced || !st->cloned_instr)
         continue;
      if (!_mesa_hash_table_search(&replaced_clones, st->cloned_instr))
         _mesa_hash_table_insert(&replaced_clones, st->cloned_instr, st);
   }

   unsigned *uncovered_users = malloc(n * sizeof(*uncovered_users));
   memcpy(uncovered_users, stay_users, n * sizeof(*uncovered_users));
   bool *promoted = calloc(n, sizeof(*promoted));
   bool *evicted_alive = calloc(n, sizeof(*evicted_alive));
   uint32_t *visit_gen = calloc(n, sizeof(*visit_gen));
   uint32_t gen = 0;
   uint32_t *cone_gen = calloc(n, sizeof(*cone_gen));
   uint32_t cur_cone_gen = 0;
   unsigned *temp_rem = calloc(n, sizeof(*temp_rem));
   unsigned *stack = malloc(n * sizeof(*stack));
   unsigned *cone_nodes = malloc(n * sizeof(*cone_nodes));
   unsigned *resurrect_nodes = malloc(n * sizeof(*resurrect_nodes));

   struct promoted_ancestor *phase_a = malloc(num_promos * sizeof(*phase_a));
   unsigned num_phase_a = 0;

   /* Phase A: select a strict anti-chain of staying ancestors that eliminate
    * high-value memory/CF work and decisively beat the true resurrection cost
    * of the lowest-density unprotected general-prefix tail. Promotions that
    * require zero evictions (fitting into existing tail/gaps or reusing an
    * already-stored clone) are deferred to Phase B to avoid reallocation churn.
    */
   int tail = (int)num_unique_gen - 1;
   unsigned free_tail =
      limit > size[nir_preamble_class_general]
         ? limit - size[nir_preamble_class_general]
         : 0;

   for (unsigned i = 0; i < num_promos; i++) {
      struct promoted_ancestor p = promos[i];
      const unsigned idx = p.def->index;
      if (p.class != nir_preamble_class_general)
         continue;
      if (uncovered_users[idx] == 0 || evicted_alive[idx])
         continue;
      if (has_promoted_staying_ancestor(ctx, defs_by_idx, promoted, p.def,
                                        visit_gen, &gen, stack, n))
         continue;

      /* Already stored in the preamble? Let Phase B reuse it without churning
       * the general allocation. */
      def_state *st = &ctx->states[idx];
      if (_mesa_hash_table_search(&replaced_clones, st->cloned_instr))
         continue;

      /* Fits in unused tail space without evicting anything? Let Phase B place
       * it cleanly in-place with zero evictions. */
      if (p.eff_size <= free_tail)
         continue;

      /* Compute the EXACT dead cone killed in main by promoting p.def. */
      unsigned num_cone = 0;
      const float true_saved = compute_killed_cone(
         ctx, defs_by_idx, uncovered_users, evicted_alive, p.def, cone_gen,
         &cur_cone_gen, temp_rem, stack, cone_nodes, n, &num_cone);
      if (num_cone <= 1 && instr_is_trivial_pack_or_move(nir_def_instr(p.def)))
         continue;

      const float true_benefit =
         true_saved - options->rewrite_cost_cb(p.def, options->cb_data);
      if (true_saved <= 0.0f || true_benefit <= 0.0f)
         continue;

      /* Only evict existing preamble slots to promote a uniform if/else phi
       * that eliminates a uniform control-flow diamond (and its loads) from
       * main. Never evict slots for standalone loads or ALU ops. */
      const nir_instr *pi = nir_def_instr(p.def);
      if (pi->type != nir_instr_type_phi)
         continue;

      const float true_density = true_saved / p.eff_size;
      p.stay_val = true_saved;
      p.benefit = true_benefit;
      p.density = true_density;

      int new_tail = tail;
      unsigned new_free_tail = free_tail;
      unsigned needed = p.eff_size - new_free_tail;
      new_free_tail = 0;

      unsigned freed = 0;
      float evict_cost = 0.0f;
      bool can_evict = true;
      unsigned num_res_nodes = 0;
      const uint32_t rgen = ++gen;

      while (freed < needed && new_tail >= 0) {
         def_state *e = unique_gen[new_tail];
         const unsigned e_idx = (unsigned)(e - ctx->states);
         if (candidate_protected_from_eviction(defs_by_idx[e_idx])) {
            can_evict = false;
            break;
         }
         const float e_density = e->value / e->size;
         if (true_density <= 1.5f * e_density) {
            can_evict = false;
            break;
         }
         evict_cost += resurrect_cost_for_candidate(
            ctx, defs_by_idx, group_head, group_next, evicted_alive, cone_gen,
            cur_cone_gen, temp_rem, e, visit_gen, rgen, stack, resurrect_nodes,
            &num_res_nodes, n);
         freed += e->size;
         new_tail--;
      }

      if (can_evict && freed >= needed && true_benefit > 1.5f * evict_cost) {
         tail = new_tail;
         free_tail = new_free_tail + (freed - needed);
         promoted[idx] = true;
         mark_evicted_staying_deps(ctx, defs_by_idx, evicted_alive,
                                   resurrect_nodes, num_res_nodes, stack, n);
         mark_staying_cone_covered(ctx, defs_by_idx, uncovered_users, p.def,
                                   stack, n);
         phase_a[num_phase_a++] = p;
      }
   }

   if (num_phase_a > 0) {
      candidates = realloc(candidates,
                           (num_candidates + num_phase_a) * sizeof(*candidates));
      *candidates_ptr = candidates;

      for (unsigned i = 0; i < num_phase_a; i++) {
         const struct promoted_ancestor *p = &phase_a[i];
         def_state *st = &ctx->states[p->def->index];
         st->may_replace = true;
         st->value = p->stay_val;
         st->benefit = p->benefit;
         st->size = p->full_size;
         st->full_size = p->full_size;
         st->align = p->align;
         st->class = p->class;
         st->orig_class = p->class;
         st->components = nir_component_mask(p->def->num_components);
         *trim_ptr |= options->trim_unused_components &&
                      p->def->num_components > 1;
         candidates[num_candidates++] = st;
      }
      *num_candidates_ptr = num_candidates;

      /* Reset replacement state and restore full component sizes before a
       * clean re-allocation from initial_size. */
      for (unsigned j = 0; j < n; j++) {
         def_state *st = &ctx->states[j];
         st->replaced = false;
         if (st->may_replace && defs_by_idx[j]) {
            st->components = nir_component_mask(defs_by_idx[j]->num_components);
            st->size = st->full_size;
         }
      }

      if (*trim_ptr) {
         join_merged_clones(ctx, n);
         trim_candidates(ctx, impl, n);
      }

      qsort(candidates, num_candidates, sizeof(*candidates), candidate_sort);
      run_allocation_rounds(ctx, impl, candidates, num_candidates,
                            multiple_classes, *trim_ptr, initial_size, size,
                            gaps, num_gaps_ptr, max_gaps, NULL);
   }

   /* Phase B: zero-eviction backfill of any remaining alignment gaps or tail
    * space (or reuse of an already-stored clone) with staying non-candidate
    * ancestors. */
   bool have_free_space = (*num_gaps_ptr > 0) ||
                          (size[nir_preamble_class_general] < limit);
   if (have_free_space || _mesa_hash_table_num_entries(&replaced_clones) > 0) {
      /* Refresh staying state after Phase A (if it ran). */
      if (num_phase_a > 0) {
         for (unsigned j = 0; j < n; j++) {
            if (ctx->states[j].leader)
               ctx->states[j].replaced = ctx->states[j].leader->replaced;
         }
         compute_stays_only(ctx, impl);
         _mesa_hash_table_clear(&replaced_clones, NULL);
         for (unsigned i = 0; i < num_candidates; i++) {
            def_state *st = candidates[i];
            if (st->replaced &&
                !_mesa_hash_table_search(&replaced_clones, st->cloned_instr))
               _mesa_hash_table_insert(&replaced_clones, st->cloned_instr, st);
         }
         for (unsigned j = 0; j < n; j++) {
            def_state *st = &ctx->states[j];
            if (st->leader && st->replaced && st->cloned_instr &&
                !_mesa_hash_table_search(&replaced_clones, st->cloned_instr))
               _mesa_hash_table_insert(&replaced_clones, st->cloned_instr, st);
         }
         memset(uncovered_users, 0, n * sizeof(*uncovered_users));
         memset(promoted, 0, n * sizeof(*promoted));
         memset(evicted_alive, 0, n * sizeof(*evicted_alive));
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               nir_def *def = nir_instr_def(instr);
               if (!def || !ctx->states[def->index].can_move ||
                   !ctx->states[def->index].stays)
                  continue;
               unsigned users = 0;
               nir_component_mask_t read = 0;
               nir_foreach_use_including_if(use, def) {
                  if (nir_src_is_if(use)) {
                     users++;
                     read |= 1;
                     continue;
                  }
                  nir_def *ud = nir_instr_def(nir_src_use_instr(use));
                  if (ud && ctx->states[ud->index].can_move &&
                      !ctx->states[ud->index].stays)
                     continue;
                  users++;
                  read |= nir_src_components_read(use);
               }
               uncovered_users[def->index] = users;
               stay_comps[def->index] = read;
            }
         }
      }

      unsigned b_cap = 16;
      unsigned num_b = 0;
      def_state **phase_b = malloc(b_cap * sizeof(*phase_b));

      for (unsigned i = 0; i < num_promos; i++) {
         const struct promoted_ancestor *p = &promos[i];
         const unsigned idx = p->def->index;
         def_state *st = &ctx->states[idx];
         if (st->may_replace || !st->stays || uncovered_users[idx] == 0)
            continue;
         if (p->class != nir_preamble_class_general)
            continue;
         if (has_promoted_staying_ancestor(ctx, defs_by_idx, promoted, p->def,
                                           visit_gen, &gen, stack, n))
            continue;

         unsigned num_cone = 0;
         const float true_saved = compute_killed_cone(
            ctx, defs_by_idx, uncovered_users, evicted_alive, p->def, cone_gen,
            &cur_cone_gen, temp_rem, stack, cone_nodes, n, &num_cone);
         if (num_cone <= 1 &&
             instr_is_trivial_pack_or_move(nir_def_instr(p->def)))
            continue;

         const float true_benefit =
            true_saved - options->rewrite_cost_cb(p->def, options->cb_data);
         if (true_saved <= 0.0f || true_benefit <= 0.0f)
            continue;

         nir_component_mask_t comps = nir_component_mask(p->def->num_components);
         unsigned eff_size = p->full_size;
         if (options->trim_unused_components && p->def->num_components > 1 &&
             p->def->bit_size >= 32 && p->full_size % p->def->num_components == 0 &&
             stay_comps[idx]) {
            comps = stay_comps[idx];
            eff_size = p->full_size / p->def->num_components *
                       util_bitcount(comps);
            if (comps == nir_component_mask(p->def->num_components))
               eff_size = p->full_size;
         }

         if (instr_is_buffer_descriptor_load(nir_def_instr(p->def)) &&
             comps != nir_component_mask(p->def->num_components))
            continue;

         struct hash_entry *ce =
            _mesa_hash_table_search(&replaced_clones, st->cloned_instr);
         if (ce) {
            const def_state *existing = ce->data;
            if (existing->leader || existing->components != comps)
               continue;
            st->offset = existing->offset;
            st->class = existing->class;
         } else {
            unsigned off = 0;
            if (!try_place_in_gaps_or_tail(size, limit, gaps, num_gaps_ptr,
                                           max_gaps, eff_size, p->align, &off))
               continue;
            st->offset = off;
            st->class = nir_preamble_class_general;
            _mesa_hash_table_insert(&replaced_clones, st->cloned_instr, st);
         }

         st->may_replace = true;
         st->replaced = true;
         st->value = true_saved;
         st->benefit = true_benefit;
         st->full_size = p->full_size;
         st->size = eff_size;
         st->align = p->align;
         st->orig_class = nir_preamble_class_general;
         st->components = comps;

         promoted[idx] = true;
         mark_staying_cone_covered(ctx, defs_by_idx, uncovered_users, p->def,
                                   stack, n);

         if (num_b == b_cap) {
            b_cap *= 2;
            phase_b = realloc(phase_b, b_cap * sizeof(*phase_b));
         }
         phase_b[num_b++] = st;
      }

      if (num_b > 0) {
         candidates = realloc(candidates,
                              (num_candidates + num_b) * sizeof(*candidates));
         *candidates_ptr = candidates;
         memcpy(candidates + num_candidates, phase_b,
                num_b * sizeof(*candidates));
         *num_candidates_ptr = num_candidates + num_b;
      }
      free(phase_b);
   }

   _mesa_hash_table_fini(&replaced_clones, NULL);
   free(unique_gen);
   free(group_head);
   free(group_next);
   free(uncovered_users);
   free(promoted);
   free(evicted_alive);
   free(visit_gen);
   free(cone_gen);
   free(temp_rem);
   free(stack);
   free(cone_nodes);
   free(resurrect_nodes);
   free(phase_a);
   free(promos);
   free(defs_by_idx);
   free(stay_users);
   free(stay_val);
   free(stay_comps);
}

static nir_intrinsic_instr *
store_candidate(nir_builder *b, const def_state *state)
{
   b->cursor = nir_after_instr_and_phis(state->cloned_instr);

   nir_def *value = nir_instr_def(state->cloned_instr);
   if (state->components != nir_component_mask(value->num_components))
      value = nir_channels(b, value, state->components);

   return nir_store_preamble(b, value, .base = state->offset,
                             .preamble_class = state->class);
}

/* Make the uses of a definition read a load that has only some of its
 * components.
 */
static void
rewrite_uses_trimmed(nir_builder *b, nir_def *def, nir_def *load,
                     nir_component_mask_t components)
{
   nir_def *vec = NULL;

   nir_foreach_use_including_if_safe(use, def) {
      assert(!nir_src_is_if(use) && "a scalar is never trimmed");

      if (nir_src_use_instr(use)->type == nir_instr_type_alu &&
          !(nir_src_components_read(use) & ~components)) {
         nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(use));
         nir_alu_src *src = container_of(use, nir_alu_src, src);
         for (unsigned c = 0; c < NIR_MAX_VEC_COMPONENTS; c++) {
            if (nir_alu_instr_channel_used(alu, src - alu->src, c))
               src->swizzle[c] =
                  util_bitcount(components & BITFIELD_MASK(src->swizzle[c]));
         }
         nir_src_rewrite(use, load);
         continue;
      }

      /* A store of some components, or an instruction that goes away when its
       * own uses are rewritten.
       */
      if (!vec) {
         nir_def *undef = nir_undef(b, 1, def->bit_size);
         nir_def *comps[NIR_MAX_VEC_COMPONENTS];
         unsigned loaded = 0;
         for (unsigned c = 0; c < def->num_components; c++)
            comps[c] = components & BITFIELD_BIT(c)
                          ? nir_channel(b, load, loaded++) : undef;
         vec = nir_vec(b, comps, def->num_components);
      }
      nir_src_rewrite(use, vec);
   }
}

static bool
mark_reconstructed(nir_src *src, void *state)
{
   BITSET_WORD *reconstructed_defs = state;
   BITSET_SET(reconstructed_defs, src->ssa->index);
   return true;
}

/*
 * If a phi is moved into the preamble, then the if it depends on must also be
 * moved. However, it is not necessary to consider any nested control flow. As
 * an example, if we have a shader:
 *
 *    if (not moveable condition) {
 *       if (moveable condition) {
 *          x = moveable
 *       }
 *       y = phi x, moveable
 *       z = floor y
 *    }
 *
 * Then if 'z' is in the replace set, we need to reconstruct the inner if, but
 * not the outer if, unless there's also speculation to worry about.
 *
 * We do this by marking defs that need to be reconstructed, with a backwards
 * sweep of the program (compatible with reverse dominance), and marking the
 * if's preceding reconstructed phis.
 */
static void
analyze_reconstructed(opt_preamble_ctx *ctx, nir_function_impl *impl)
{
   nir_foreach_block_reverse(block, impl) {
      /* If an if-statement is reconstructed, its condition must be as well */
      nir_if *nif = nir_block_get_following_if(block);
      if (nif && _mesa_set_search(ctx->reconstructed_ifs, nif))
         BITSET_SET(ctx->reconstructed_defs, nif->condition.ssa->index);

      nir_foreach_instr_reverse(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;

         def_state *state = &ctx->states[def->index];

         /* Anything that's replaced must be reconstructed */
         if (state->may_replace)
            BITSET_SET(ctx->reconstructed_defs, def->index);
         else if (!BITSET_TEST(ctx->reconstructed_defs, def->index))
            continue;

         /* If it must be reconstructed, it better be moveable */
         assert(state->can_move);

         /* Anything that depends on something reconstructed is reconstructed */
         nir_foreach_src(instr, mark_reconstructed, ctx->reconstructed_defs);

         /* Reconstructed phis need their ifs reconstructed */
         if (instr->type == nir_instr_type_phi) {
            nir_cf_node *prev_node = nir_cf_node_prev(&instr->block->cf_node);

            /* Invariants guaranteed by can_move_instr */
            assert(prev_node != NULL);
            assert(prev_node->type == nir_cf_node_if);

            nir_if *nif = nir_cf_node_as_if(prev_node);
            assert(can_move_src(&nif->condition, ctx));

            /* Mark the if for reconstruction */
            _mesa_set_add(ctx->reconstructed_ifs, nif);
         }
      }
   }
}

bool
nir_opt_preamble(nir_shader *shader, const nir_opt_preamble_options *options,
                 unsigned *size)
{
   opt_preamble_ctx ctx = {
      .options = options,
   };

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   ctx.states = calloc(impl->ssa_alloc, sizeof(*ctx.states));

   /* Step 1: Calculate can_move */
   calculate_can_move_for_cf_list(&ctx, &impl->body);

   if (options->share_equal_values)
      number_shared_values(&ctx, impl);

   /* Step 2: Calculate is_candidate. This is complicated by the presence of
    * non-candidate instructions like derefs whose users cannot be rewritten.
    * If a deref chain is used at all by a non-can_move thing, then any offset
    * sources anywhere along the chain should be considered candidates because
    * the entire deref chain will never be deleted, but if it's only used by
    * can_move things then it becomes subsumed by its users and none of the
    * offset sources should be considered candidates as they will be removed
    * when the users of the deref chain are moved. We need to replace "are
    * there any non-can_move users" with "are there any non-can_move users,
    * *recursing through non-candidate users*". We do this by walking backward
    * and marking when a non-candidate instruction must stay in the final
    * program because it has a non-can_move user, including recursively.
    */
   unsigned num_candidates = 0;
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;

         def_state *state = &ctx.states[def->index];
         if (!state->can_move)
            continue;

         state->value = get_instr_cost(instr, options);
         bool is_candidate = !avoid_instr(instr, options);
         state->candidate = false;
         state->must_stay = false;
         nir_foreach_use_including_if(use, def) {
            bool is_can_move_user;

            if (nir_src_is_if(use)) {
               is_can_move_user = false;
            } else {
               nir_def *use_def = nir_instr_def(nir_src_use_instr(use));
               is_can_move_user = use_def != NULL &&
                                  ctx.states[use_def->index].can_move &&
                                  !ctx.states[use_def->index].must_stay;
            }

            if (is_can_move_user) {
               state->can_move_users++;
            } else {
               if (is_candidate)
                  state->candidate = true;
               else
                  state->must_stay = true;
            }
         }

         if (state->candidate)
            num_candidates++;
      }
   }

   if (num_candidates == 0) {
      free(ctx.states);
      free(ctx.value_rep);
      free(ctx.defs);
      return false;
   }

   /* With share_equal_values: the first candidate of each value, by value
    * representative. */
   def_state **group_leader =
      options->share_equal_values
         ? calloc(impl->ssa_alloc, sizeof(*group_leader))
         : NULL;

   def_state **candidates = malloc(sizeof(*candidates) * num_candidates);
   unsigned candidate_idx = 0;
   unsigned total_size = 0;
   bool multiple_classes = false;
   bool trim = false;

   /* Step 3: Calculate value of candidates by propagating downwards. We try
    * to share the value amongst can_move uses, in case there are multiple.
    * This won't always find the most optimal solution, but is hopefully a
    * good heuristic.
    *
    * Note that we use the can_move adjusted in the last pass, because if a
    * can_move instruction cannot be moved because it's not a candidate and it
    * has a non-can_move source then we don't want to count it as a use.
    *
    * While we're here, also collect an array of candidates.
    */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;

         def_state *state = &ctx.states[def->index];
         if (!state->can_move || state->must_stay)
            continue;

         ctx.def = def;
         nir_foreach_src(instr, update_src_value, &ctx);

         /* If this instruction is a candidate, its value shouldn't be
          * propagated so we skip dividing it.
          *
          * Note: if it's can_move but not a candidate, then all its users
          * must be can_move, so if there are no users then it must be dead.
          */
         if (!state->candidate && !state->must_stay) {
            if (state->can_move_users > 0)
               state->value /= state->can_move_users;
            else
               state->value = 0;
         }

         if (state->candidate) {
            state->benefit = state->value -
                             options->rewrite_cost_cb(def, options->cb_data);

            if (state->benefit > 0) {
               options->def_size(def, &state->size, &state->align,
                                 &state->class);
               state->orig_class = state->class;
               state->full_size = state->size;
               state->components = nir_component_mask(def->num_components);
               trim |= options->trim_unused_components &&
                       def->num_components > 1;

               /* A candidate equal to an earlier one shares its storage: the
                * group is worth the sum of its members and costs one slot.
                */
               if (group_leader) {
                  def_state **leader =
                     &group_leader[ctx.value_rep[def->index]];
                  if (*leader && (*leader)->size == state->size &&
                      (*leader)->align == state->align &&
                      (*leader)->class == state->class) {
                     state->leader = *leader;
                     join_slots(state, *leader);
                     /* Its computation is reconstructed in the preamble and
                      * stores the shared value under its own conditions.
                      */
                     state->may_replace = true;
                     (*leader)->value += state->value;
                     (*leader)->benefit += state->benefit;
                     continue;
                  }
                  if (!*leader)
                     *leader = state;
               }

               candidates[candidate_idx++] = state;
               state->may_replace = true;
               multiple_classes |= (state->class != nir_preamble_class_general);
            }
         }
      }
   }

   assert(candidate_idx <= num_candidates);
   num_candidates = candidate_idx;

   if (num_candidates == 0) {
      free(ctx.states);
      free(ctx.value_rep);
      free(ctx.defs);
      free(group_leader);
      free(candidates);
      return false;
   }

   if (trim)
      trim_candidates(&ctx, impl, impl->ssa_alloc);

   for (unsigned i = 0; i < num_candidates; i++) {
      total_size = ALIGN_POT(total_size, candidates[i]->align);
      total_size += candidates[i]->size;
   }

   /* Step 4: If all candidates don't fit in the available space, sort them so
    * we prioritize more valuable candidates. Assuming there is no expression
    * sharing, this is similar to the 0-1 knapsack problem, except when there is
    * a gap introduced by alignment. We use a well-known greedy approximation,
    * sorting by value divided by size.
    */
   if (multiple_classes ||
       (((*size) + total_size) > options->preamble_storage_size[0])) {

      qsort(candidates, num_candidates, sizeof(*candidates), candidate_sort);
   }

   free(group_leader);

   /* Determine which if's need to be reconstructed, based on the replacements
    * we did.
    */
   ctx.reconstructed_ifs = _mesa_pointer_set_create(NULL);
   ctx.reconstructed_defs = BITSET_CALLOC(impl->ssa_alloc);
   analyze_reconstructed(&ctx, impl);

   /* If we make progress analyzing speculation, we need to re-analyze
    * reconstructed defs to get the if-conditions in there.
    */
   if (analyze_speculation_for_cf_list(&ctx, &impl->body))
      analyze_reconstructed(&ctx, impl);

   /* Step 5: Actually do the replacement. */
   struct hash_table remap_table;
   _mesa_pointer_hash_table_init(&remap_table, NULL);
   nir_function_impl *preamble =
      nir_shader_get_preamble(impl->function->shader);
   nir_builder preamble_builder = nir_builder_at(nir_before_impl(preamble));
   nir_builder *b = &preamble_builder;
   struct set instr_set;
   nir_instr_set_init(&instr_set, NULL);
   replace_for_cf_list(b, &ctx, &remap_table, &impl->body, &instr_set);
   _mesa_set_fini(&instr_set, NULL);

   /* Allocate storage to the cloned candidates. A candidate that gets some
    * removes uses from the main shader, which can leave components of others
    * unread. Trim those, and use the room for the next candidates.
    *
    * With a single class, trimming never moves a candidate up, so everything
    * that had storage keeps it. The components were found assuming no more
    * than that.
    */
   if (trim) {
      join_merged_clones(&ctx, impl->ssa_alloc);
      trim_candidates(&ctx, impl, impl->ssa_alloc);
   }

   /* Without multiple classes, the caller's array may cover the general class
    * only. */
   unsigned initial_size[nir_preamble_num_classes] = {0};
   const unsigned size_count =
      multiple_classes ? nir_preamble_num_classes : 1;
   memcpy(initial_size, size, size_count * sizeof(*size));

   storage_gap gaps[256];
   unsigned num_gaps = 0;
   unsigned general_prefix_end = num_candidates;
   run_allocation_rounds(&ctx, impl, candidates, num_candidates,
                         multiple_classes, trim, initial_size, size, gaps,
                         &num_gaps, ARRAY_SIZE(gaps), &general_prefix_end);

   promote_saturated_ancestors(&ctx, impl, &candidates, &num_candidates,
                               general_prefix_end, multiple_classes, &trim,
                               initial_size, size, gaps, &num_gaps,
                               ARRAY_SIZE(gaps));

   /* Store the candidates and map them to their stores. Reuse existing stores
    * where multiple candidates map to the same cloned instruction in the
    * preamble.
    */
   struct hash_table candidate_store_map;
   _mesa_pointer_hash_table_init(&candidate_store_map, NULL);

   /* With share_equal_values: if a group's leader sits inside a reconstructed
    * if but another member of the same value group was cloned unconditionally,
    * emit a single unconditional store for the group and skip per-branch
    * conditional stores.
    */
   if (options->share_equal_values) {
      for (unsigned i = 0; i < impl->ssa_alloc; i++) {
         def_state *state = &ctx.states[i];
         def_state *leader = state->leader;
         if (!leader || !leader->replaced || leader->cloned_unconditionally ||
             !state->cloned_unconditionally)
            continue;

         assert(state->cloned_instr);
         state->offset = leader->offset;
         state->class = leader->class;
         state->components = leader->components;
         state->store = store_candidate(b, state);
         if (!_mesa_hash_table_search(&candidate_store_map,
                                      leader->cloned_instr)) {
            _mesa_hash_table_insert(&candidate_store_map, leader->cloned_instr,
                                    state->store);
         }
         leader->store = state->store;
         leader->cloned_unconditionally = true;
      }
   }

   for (unsigned i = 0; i < num_candidates; i++) {
      def_state *state = candidates[i];
      if (!state->replaced || state->store)
         continue;

      struct hash_entry *store_entry =
         _mesa_hash_table_search(&candidate_store_map, state->cloned_instr);
      if (store_entry) {
         state->store = store_entry->data;
      } else {
         state->store = store_candidate(b, state);
         _mesa_hash_table_insert(&candidate_store_map, state->cloned_instr,
                                 state->store);
      }
   }

   /* Members of a shared group take the leader's slot. Each member's own
    * reconstructed computation stores the same value there, so a use is
    * covered by a store under exactly its own (uniform) conditions. A store
    * is redundant when the leader's value is stored outside any reconstructed
    * if: either the leader itself was cloned unconditionally, or an
    * unconditional member already stored the group's value above.
    */
   if (options->share_equal_values) {
      for (unsigned i = 0; i < impl->ssa_alloc; i++) {
         def_state *state = &ctx.states[i];
         def_state *leader = state->leader;
         if (!leader || !leader->store)
            continue;

         state->offset = leader->offset;
         state->class = leader->class;

         nir_instr *instr = state->cloned_instr;
         assert(instr);
         if (leader->cloned_unconditionally) {
            state->store = leader->store;
            continue;
         }

         struct hash_entry *store_entry =
            _mesa_hash_table_search(&candidate_store_map, instr);
         if (store_entry) {
            /* The clone was merged with one that already stores this value. */
            state->store = store_entry->data;
            state->offset = nir_intrinsic_base(state->store);
            state->class = nir_intrinsic_preamble_class(state->store);
         } else {
            state->store = store_candidate(b, state);
            _mesa_hash_table_insert(&candidate_store_map, instr, state->store);
         }
      }
   }

   nir_builder builder = nir_builder_create(impl);
   b = &builder;

   unsigned max_index = impl->ssa_alloc;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;

         /* Ignore new load_preamble instructions */
         if (def->index >= max_index)
            continue;

         def_state *state = &ctx.states[def->index];
         if (!state->store)
            continue;

         b->cursor = nir_after_instr_and_phis(instr);

         nir_def *new_def =
            nir_load_preamble(b, util_bitcount(state->components),
                              def->bit_size, .base = state->offset,
                              .preamble_class = state->class);

         if (new_def->num_components == def->num_components)
            nir_def_rewrite_uses(def, new_def);
         else
            rewrite_uses_trimmed(b, def, new_def, state->components);
         nir_instr_free_and_dce(instr);
      }
   }

   nir_progress(true, impl, nir_metadata_control_flow);

   _mesa_hash_table_fini(&remap_table, NULL);
   _mesa_hash_table_fini(&candidate_store_map, NULL);
   free(candidates);
   free(ctx.states);
   free(ctx.value_rep);
   free(ctx.defs);
   free(ctx.reconstructed_defs);
   _mesa_set_destroy(ctx.reconstructed_ifs, NULL);
   return true;
}
